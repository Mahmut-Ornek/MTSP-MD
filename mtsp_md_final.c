/*
===============================================================================
MTSP-MD ALNS SOLVER - FINAL SINGLE-FILE C IMPLEMENTATION
===============================================================================

Problem:
    Multi-Visit Traveling Salesman Problem with Multi-Drones (MTSP-MD)

What this code implements:
    - One truck starting and ending at depot 0
    - Multiple drones carried by the truck
    - Drone trips with:
        launch node
        one or more drone-served customers
        retrieval node
    - Drone payload feasibility
    - Drone energy feasibility with payload-dependent energy consumption
    - Truck-drone synchronization
    - Drone hovering energy at retrieval node
    - Drone availability limit R using interval overlap checking
    - ALNS optimization:
        destroy operators
        repair operators
        simulated annealing acceptance
        adaptive operator weights
    - CPM-like forward timing evaluation along the truck route and drone trips

Important modeling assumptions:
    1. Node 0 is the depot.
    2. Every customer is served exactly once, either by truck or drone.
    3. Launch and retrieval nodes must be truck nodes.
    4. A drone trip launches when the truck departs from the launch node.
    5. The truck cannot depart from the retrieval node before the drone arrives.
    6. If a drone arrives before the truck reaches the retrieval node, it hovers.
    7. Hovering consumes energy.
    8. Multiple drone trips may be active at once, but not more than R.
    9. This is a heuristic solver, not an exact MILP solver.

Compile:
    gcc mtsp_md_final.c -O2 -Wall -Wextra -lm -o mtsp_md_final

Run:
    ./mtsp_md_final instance.txt

Input format:
    N R Q THETA ALPHA DRONE_WEIGHT TRUCK_SPEED DRONE_SPEED
    x0 y0 demand0 serviceTruck0 serviceDrone0
    x1 y1 demand1 serviceTruck1 serviceDrone1
    ...
    xN yN demandN serviceTruckN serviceDroneN

Where:
    N              = number of customers, excluding depot
    R              = number of drones on truck
    Q              = drone payload capacity
    THETA          = drone battery capacity
    ALPHA          = energy consumption coefficient
    DRONE_WEIGHT   = drone self-weight
    TRUCK_SPEED    = truck speed
    DRONE_SPEED    = drone speed

Example instance.txt:
    8 2 35 800 1 5 1 2
    50 50 0 0 0              -----> NODE 0 (DEPOT)
    10 20 4 1 1
    20 30 5 1 1
    60 10 7 1 1
    80 80 8 1 1
    25 90 3 1 1
    55 70 6 1 1
    90 30 9 1 1
    15 60 2 1 1

Output:
    - Best makespan found
    - Feasibility status
    - Truck route
    - Drone trips
    - Operator weights

===============================================================================
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ========================= CONSTANTS ========================= */

#define MAX_NODES       205
#define MAX_TRIPS       500
#define MAX_TRIP_NODES  30
#define MAX_ITER        30000

#define NUM_DESTROY     5 // number of destroy operations except default destroy operator
#define NUM_REPAIR      4 // number of repair operations except default repair operator

#define INF             1e100
#define EPS             1e-9

#define INIT_TEMP       1000.0   // it starts with a high temperature to avoid local traps
#define COOLING_RATE    0.9995   // and cools down to focus on the best solution.
#define WEIGHT_REACT    0.20

#define REWARD_BEST     30.0   // These rewards helps the algorithm to understand which operations
#define REWARD_IMPROVE  15.0   // are more helpful to find best solution
#define REWARD_ACCEPT   5.0
#define REWARD_REJECT   0.5

#define REMOVE_MIN      1
#define REMOVE_FRAC     0.18

#define MAX_CANDIDATE_TRIES  100000

/* ========================= DATA STRUCTURES ========================= */

typedef struct {
    double x;
    double y;
    double demand;
    double service_truck;
    double service_drone;
} Node;             // the map of the customers -> (x,y) coordinates

typedef struct {
    int nodes[MAX_NODES];
    int length;
} Route;           // sequence in which the truck visits locations

typedef struct {
    int launch;
    int retrieve;
    int nodes[MAX_TRIP_NODES];
    int node_count; 

    /* Filled during evaluation */
    double launch_time;
    double drone_arrival_retrieve;
    double truck_arrival_retrieve;
    double retrieve_time;
    double flight_time;
    double hover_time;
    double energy_total;
} DroneTrip;

typedef struct {
    Route truck;
    DroneTrip trips[MAX_TRIPS];
    int trip_count;
} Solution;

typedef struct {
    double cost;
    int feasible;
    char reason[256];
} Evaluation; // Used to check if a solution is valid.

typedef struct {
    int cust;
    double saving;
} RemovalCandidate;

/* ========================= GLOBAL INSTANCE DATA ========================= */

int N = 0; //number of customers
int R = 0; //number of drones on truck

double Q = 0.0; //drone payload capacity
double THETA = 0.0; //drone battery capacity
double ALPHA = 0.0; //energy consumption coefficient
double DRONE_WEIGHT = 0.0;
double TRUCK_SPEED = 1.0;
double DRONE_SPEED = 2.0;

Node node_data[MAX_NODES];

double truck_time[MAX_NODES][MAX_NODES]; //A 2D matrix where truck_time[i][j] is the time it takes the TRUCK to travel from node i to node j
double drone_time[MAX_NODES][MAX_NODES]; //A 2D matrix where drone_time[i][j] is the time it takes the DRONE to travel from node i to node j

int removed_customers[MAX_NODES]; 
int removed_count = 0;

/* ALNS operator information */
double destroy_weight[NUM_DESTROY]; //weight list of the destroy operators
double repair_weight[NUM_REPAIR];  //weigth list of the repair operators

double destroy_score[NUM_DESTROY]; //accumulated points for a strategy -> higher points = better performance
double repair_score[NUM_REPAIR];

int destroy_use[NUM_DESTROY]; // counter for how many times a strategy has been used
int repair_use[NUM_REPAIR];

/* ========================= UTILITY FUNCTIONS ========================= */

static double rand01(void) {
    return (double)rand() / (double)RAND_MAX;
}

static int rand_int(int low, int high) {
    if (high <= low) return low;
    return low + rand() % (high - low + 1);
}

static double euclidean(int a, int b) {   // calculates the euclidean distance of two nodes
    double dx = node_data[a].x - node_data[b].x;    
    double dy = node_data[a].y - node_data[b].y;
    return sqrt(dx * dx + dy * dy);
}

static void compute_time_matrices(void) { //it runs once at the start of the program to fill the truck_time and drone_time tables
    for (int i = 0; i <= N; i++) {
        for (int j = 0; j <= N; j++) {
            double d = euclidean(i, j);
            truck_time[i][j] = d / TRUCK_SPEED; //it converts physical distance into time by dividing by the respective speeds
            drone_time[i][j] = d / DRONE_SPEED; // time = (distance / speed)
        }
    }
}

static void fail_and_exit(const char *msg) { // this function is used for printing error
    fprintf(stderr, "ERROR: %s\n", msg);    // message when occurs at INPUT section
    exit(EXIT_FAILURE);
}

static int is_customer(int x) { // distinguishes the depot from customers 
    return x >= 1 && x <= N;
}

/* ========================= INPUT ========================= */

static void load_instance(const char *filename) { //this function translate a plain text file into the structured data the algorithm needs to run
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        fail_and_exit("Cannot open input file.");
    }

    if (fscanf(fp, "%d %d %lf %lf %lf %lf %lf %lf", 
               &N, &R, &Q, &THETA, &ALPHA, &DRONE_WEIGHT,
               &TRUCK_SPEED, &DRONE_SPEED) != 8) {                         // it expects exactly 8 values
        fail_and_exit("Invalid first line. Expected: N R Q THETA ALPHA DRONE_WEIGHT TRUCK_SPEED DRONE_SPEED");
    }

    if (N <= 0 || N >= MAX_NODES) {       // number of nodes should be valid (0 < N < MAX_NODES)
        fail_and_exit("Invalid N.");
    }

    if (R <= 0) {                    
        fail_and_exit("Number of drones R must be positive.");
    }

    for (int i = 0; i <= N; i++) {
        if (fscanf(fp, "%lf %lf %lf %lf %lf",
                   &node_data[i].x,
                   &node_data[i].y,
                   &node_data[i].demand,
                   &node_data[i].service_truck,
                   &node_data[i].service_drone) != 5) {
            fail_and_exit("Invalid node line.");
        }
    }

    fclose(fp);
    compute_time_matrices();
}

/* ========================= BASIC SOLUTION OPERATIONS ========================= */

static Solution create_initial_solution(void) {
    Solution s;
    memset(&s, 0, sizeof(Solution));

    s.truck.length = 0;
    s.truck.nodes[s.truck.length++] = 0; // start from depot (Node 0)

    for (int i = 1; i <= N; i++) {
        s.truck.nodes[s.truck.length++] = i; // visits every customer in numerical order
    }

    s.truck.nodes[s.truck.length++] = 0; // return to the depot (Node 0)
    s.trip_count = 0; // initial solution (NO DRONE IS USED, ONLY-TRUCK ROUTE)

    return s;
}

static Solution copy_solution(const Solution *s) { // allows the algorithm to save the "Current Best" solution while it
    return *s;                                     //experiments with a "Trial" solution in a different memory space
}

static int find_truck_position(const Solution *s, int node) {
    for (int i = 0; i < s->truck.length; i++) { // searches the truck's path for a specific customer ID
        if (s->truck.nodes[i] == node) return i;
    } //this is vital when the drone needs to know where on the truck's route it should launch or land
    return -1;
}

static int is_drone_customer(const Solution *s, int customer) {
    for (int t = 0; t < s->trip_count; t++) { 
        for (int k = 0; k < s->trips[t].node_count; k++) {   // for every node in every drone trip 
            if (s->trips[t].nodes[k] == customer) return 1; //checks if a specific customer is currently assigned to any of the drone trips
        }
    }
    return 0;
}

static int is_served_exactly_once(const Solution *s, char *reason) {
    int count[MAX_NODES]; //creates a frequency array
    memset(count, 0, sizeof(count));

    for (int i = 0; i < s->truck.length; i++) { //scans the truck route, incrementing the counter for every customer found
        int c = s->truck.nodes[i];
        if (is_customer(c)) count[c]++;
    }

    for (int t = 0; t < s->trip_count; t++) { //scans all drone trips, incrementing the counter for every customer found
        for (int k = 0; k < s->trips[t].node_count; k++) {
            int c = s->trips[t].nodes[k];
            if (!is_customer(c)) {
                sprintf(reason, "Drone trip contains invalid customer %d.", c);
                return 0;
            }
            count[c]++;
        }
    }

    for (int c = 1; c <= N; c++) {  // check if each customer is served exactly once
        if (count[c] != 1) {
            sprintf(reason, "Customer %d is served %d times.", c, count[c]);
            return 0;
        }
    }

    return 1;
}

static void add_removed(int customer) { // pushes a customer into a list 
    if (!is_customer(customer)) return;
    removed_customers[removed_count++] = customer;
}

static int pop_removed(void) { //takes the last one added and hands it back to the algorithm for re-insertion
    if (removed_count <= 0) return -1;
    return removed_customers[--removed_count];
}

static void reset_removed(void) { //clears the count so the pool is fresh for the next iteration.
    removed_count = 0;
}

static void remove_truck_position(Solution *s, int pos) {
    if (pos <= 0 || pos >= s->truck.length - 1) return; // if it is depot or invalid node -> return
    for (int i = pos; i < s->truck.length - 1; i++) {
        s->truck.nodes[i] = s->truck.nodes[i + 1]; // shift all following customers one spot to the left
    }
    s->truck.length--; // decrease the length of the route
}

static void insert_truck_position(Solution *s, int pos, int customer) {
    if (s->truck.length >= MAX_NODES) return;
    if (pos < 1) pos = 1;
    if (pos > s->truck.length - 1) pos = s->truck.length - 1;

    for (int i = s->truck.length; i > pos; i--) { 
        s->truck.nodes[i] = s->truck.nodes[i - 1]; //shift all following customers one spot to the right
    }
    s->truck.nodes[pos] = customer; // place the new customer in empty slot
    s->truck.length++; // increase the length
}

static void remove_drone_trip(Solution *s, int idx) { //similar to the truck removal, but it operates on entire DroneTrip structures
    if (idx < 0 || idx >= s->trip_count) return;
    for (int i = idx; i < s->trip_count - 1; i++) { //deletes the entire flight (launch point, delivery nodes, and retrieval point)
        s->trips[i] = s->trips[i + 1]; // and shifts the remaining trips in the array
    }
    s->trip_count--;
}

/* ========================= DRONE TRIP FEASIBILITY ========================= */

static double trip_payload(const DroneTrip *trip) {
    double p = 0.0;   //sums up the demand (weight) of every customer package currently assigned to a specific drone trip
    for (int i = 0; i < trip->node_count; i++) {
        p += node_data[trip->nodes[i]].demand;
    }
    return p;
}

static double trip_flight_time_without_wait(const DroneTrip *trip) {  //without hover time
    if (trip->node_count <= 0) return INF;   // invalid

    double t = 0.0;  //total time
    int prev = trip->launch;    // initial node

    for (int i = 0; i < trip->node_count; i++) {
        int cur = trip->nodes[i]; // current node
        t += drone_time[prev][cur]; // time it takes for drone to travel from prev to cur
        t += node_data[cur].service_drone; // time it takes for drone to deliver to current node
        prev = cur; // new prev
    }

    t += drone_time[prev][trip->retrieve]; // prev to retrieve node
    return t;
}

/*
Energy model:
    Flight/serving energy depends on current payload.
    Payload decreases after each delivery.
    Hovering energy is added later using ALPHA * DRONE_WEIGHT * hover_time.
*/
static double trip_energy_without_hover(const DroneTrip *trip) {
    if (trip->node_count <= 0) return INF; //invalid

    double payload = trip_payload(trip); // initial payload (all nodes)
    double energy = 0.0;
    int prev = trip->launch;

    for (int i = 0; i < trip->node_count; i++) {
        int cur = trip->nodes[i];

        energy += ALPHA * (DRONE_WEIGHT + payload) * drone_time[prev][cur];

        /*
            During service at customer cur, package cur is still being delivered.
            So service energy uses current payload before dropping cur demand.
        */
        energy += ALPHA * (DRONE_WEIGHT + payload) * node_data[cur].service_drone;

        payload -= node_data[cur].demand; //decrease the payload after served to cur
        prev = cur; // new prev
    }

    energy += ALPHA * DRONE_WEIGHT * drone_time[prev][trip->retrieve];

    return energy;
}

static int basic_drone_trip_feasible(const DroneTrip *trip) { // check if drone trip is actually feasible
    if (trip->node_count <= 0) return 0;
    if (trip->node_count > MAX_TRIP_NODES) return 0;
    if (trip->launch == trip->retrieve) return 0;
    if (!is_customer(trip->launch) && trip->launch != 0) return 0;
    if (!is_customer(trip->retrieve) && trip->retrieve != 0) return 0;

    double p = trip_payload(trip);
    if (p > Q + EPS) return 0;

    double e = trip_energy_without_hover(trip);
    if (e > THETA + EPS) return 0;

    return 1;
}

/* ========================= EVALUATION WITH SYNCHRONIZATION ========================= */

/*
This evaluator performs forward timing along the truck route.

For each truck node:
    - truck arrives
    - truck performs service if it is a truck-served customer
    - truck may have to wait for drones retrieving at that node
    - truck departs
    - drones launching from this node start exactly at truck departure

Because a drone retrieval can delay truck departure at a later node, we repeat
forward propagation until times become stable. This is CPM-like relaxation on
the precedence graph formed by truck arcs and drone trip arcs.
*/
static Evaluation evaluate_solution(Solution *s) {
    Evaluation ev;
    ev.cost = INF;   //initial cost
    ev.feasible = 0;
    strcpy(ev.reason, "Unknown.");

    if (!is_served_exactly_once(s, ev.reason)) {   // if not return INF
        return ev;
    }

    // Check route starts and ends at depot 
    if (s->truck.length < 2 || s->truck.nodes[0] != 0 || s->truck.nodes[s->truck.length - 1] != 0) {
        strcpy(ev.reason, "Truck route must start and end at depot 0.");
        return ev;
    }

    //Check drone trips have truck launch/retrieval nodes and correct order 
    for (int t = 0; t < s->trip_count; t++) {
        DroneTrip *dt = &s->trips[t];

        if (!basic_drone_trip_feasible(dt)) { // check if specific drone trip is feasible
            sprintf(ev.reason, "Drone trip %d violates basic payload/energy/structure feasibility.", t);
            return ev;
        }

        int lp = find_truck_position(s, dt->launch);
        int rp = find_truck_position(s, dt->retrieve);

        if (lp < 0 || rp < 0) {
            sprintf(ev.reason, "Drone trip %d launch/retrieve node is not on truck route.", t);
            return ev;
        }

        if (lp >= rp) {
            sprintf(ev.reason, "Drone trip %d retrieval must appear after launch on truck route.", t);
            return ev;
        }
    }

    double arr[MAX_NODES];    //arrival
    double dep[MAX_NODES];    //departure

    for (int i = 0; i < s->truck.length; i++) { //initialization
        arr[i] = 0.0;
        dep[i] = 0.0;
    }

    int stable = 0;

    for (int pass = 0; pass < s->truck.length + s->trip_count + 10; pass++) {
        double old_end = dep[s->truck.length - 1]; //saves the final return time to depot

        arr[0] = 0.0;
        dep[0] = 0.0;

        for (int pos = 1; pos < s->truck.length; pos++) {
            int prev_node = s->truck.nodes[pos - 1];
            int cur_node = s->truck.nodes[pos];

            arr[pos] = dep[pos - 1] + truck_time[prev_node][cur_node]; // calculates the truck's arrival time

            double service = 0.0;
            if (is_customer(cur_node) && !is_drone_customer(s, cur_node)) { // calculate the service time if served by truck
                service = node_data[cur_node].service_truck;
            }

            dep[pos] = arr[pos] + service; // calculate the departure time
        }

        //Drone retrieval constraints can delay truck departure at retrieval nodes 
        for (int t = 0; t < s->trip_count; t++) {
            DroneTrip *dt = &s->trips[t];

            int lp = find_truck_position(s, dt->launch);
            int rp = find_truck_position(s, dt->retrieve);

            double launch_time = dep[lp];    // launch time of the drone equals departure time of truck
            double flight = trip_flight_time_without_wait(dt); 
            double drone_arrival = launch_time + flight;

            if (dep[rp] < drone_arrival) {  // if departure time of the truck in retrieval node less than drone arrival time
                double delay = drone_arrival - dep[rp]; // calculates the delay
                for (int k = rp; k < s->truck.length; k++) {
                    dep[k] += delay; // add delay to departures after retrieval node including
                    if (k + 1 < s->truck.length) {
                        arr[k + 1] += delay; 
                    }
                }
            }
        }
        /*
        Check if there is a difference between prev final return time and
        new final return time. If not stable = 1 and break the loop.
        */

        if (fabs(dep[s->truck.length - 1] - old_end) < 1e-7) { 
            stable = 1;
            break;
        }
    }

    if (!stable) { //if not stable
        strcpy(ev.reason, "Timing propagation did not stabilize.");
        return ev;
    }

    /*
        Fill trip timing and check hovering energy.
        Hovering occurs if drone arrives at retrieve node before truck arrival.
    */
    for (int t = 0; t < s->trip_count; t++) {
        DroneTrip *dt = &s->trips[t];

        int lp = find_truck_position(s, dt->launch);
        int rp = find_truck_position(s, dt->retrieve);

        dt->launch_time = dep[lp];
        dt->flight_time = trip_flight_time_without_wait(dt);
        dt->drone_arrival_retrieve = dt->launch_time + dt->flight_time;
        dt->truck_arrival_retrieve = arr[rp];
        dt->retrieve_time = dep[rp];

        dt->hover_time = 0.0;
        if (dt->drone_arrival_retrieve < dt->truck_arrival_retrieve) { //if drone arrives before truck
            dt->hover_time = dt->truck_arrival_retrieve - dt->drone_arrival_retrieve; //calculates hover time
        }

        dt->energy_total = trip_energy_without_hover(dt)
                         + ALPHA * DRONE_WEIGHT * dt->hover_time; //new energy consumption with hover time

        if (dt->energy_total > THETA + EPS) {
            sprintf(ev.reason, "Drone trip %d violates energy after hovering.", t);
            return ev;
        }
    }

    /*
        Check drone availability R.
        A trip occupies one drone from launch_time until retrieve_time.
        If more than R trips overlap at any event time, infeasible.
    */
    for (int i = 0; i < s->trip_count; i++) {
        double time_i = s->trips[i].launch_time + 1e-7;
        int active = 0;

        for (int j = 0; j < s->trip_count; j++) {
            if (s->trips[j].launch_time <= time_i + EPS &&
                s->trips[j].retrieve_time > time_i + EPS) {
                active++;
            }
        }

        if (active > R) {
            sprintf(ev.reason, "Drone availability exceeded: %d active drones but R=%d.", active, R);
            return ev;
        }
    }

    ev.cost = dep[s->truck.length - 1]; //return time to the depot
    ev.feasible = 1;
    strcpy(ev.reason, "Feasible.");
    return ev;
}

/* ========================= INSERTION HELPERS ========================= */

static double truck_insertion_delta(const Solution *s, int customer, int pos) {
    int a = s->truck.nodes[pos - 1];
    int b = s->truck.nodes[pos];
    return truck_time[a][customer] + truck_time[customer][b] - truck_time[a][b] // cost of inserting customer between a and b
           + node_data[customer].service_truck;
}

static void insert_truck_best(Solution *s, int customer) {
    double best = INF;
    int best_pos = 1;  

    for (int pos = 1; pos < s->truck.length; pos++) {
        double d = truck_insertion_delta(s, customer, pos);
        if (d < best) { // if new cost is less than best
            best = d; // new best
            best_pos = pos;
        }
    }

    insert_truck_position(s, best_pos, customer); // insert the customer to the best_pos
}


//Try to add customer as a new drone trip between truck positions lp and rp.

static int build_single_customer_drone_trip(const Solution *s, int customer, int lp, int rp, DroneTrip *out) {
    if (lp < 0 || rp <= lp || rp >= s->truck.length) return 0;
    if (s->trip_count >= MAX_TRIPS) return 0;

    memset(out, 0, sizeof(DroneTrip));
    out->launch = s->truck.nodes[lp];
    out->retrieve = s->truck.nodes[rp];
    out->nodes[0] = customer; // single customer trip
    out->node_count = 1;

    return basic_drone_trip_feasible(out); // check if trip is feasible
}

/*
Insert customer by creating a new feasible drone trip.
This checks full solution feasibility, not only local feasibility.
*/
static int insert_drone_best_new_trip(Solution *s, int customer) {
    double best_cost = INF;
    int best_lp = -1, best_rp = -1;
    DroneTrip best_trip;

    int tries = 0;

    for (int lp = 0; lp < s->truck.length - 1; lp++) { // tries every lp rp combination
        for (int rp = lp + 1; rp < s->truck.length; rp++) {
            if (++tries > MAX_CANDIDATE_TRIES) break;

            DroneTrip candidate_trip;
            if (!build_single_customer_drone_trip(s, customer, lp, rp, &candidate_trip)) {
                continue; // continue if not feasible
            }

            Solution temp = *s;
            temp.trips[temp.trip_count++] = candidate_trip;

            Evaluation ev = evaluate_solution(&temp);
            if (ev.feasible && ev.cost < best_cost) {
                best_cost = ev.cost;
                best_lp = lp;
                best_rp = rp;
                best_trip = candidate_trip;
            }
        }
    }

    if (best_lp >= 0 && best_rp >= 0) {
        s->trips[s->trip_count++] = best_trip;  // finally add best trip to trips
        return 1;
    }

    return 0;
}


//Try to insert customer into existing drone trips at every position.
static int insert_into_existing_drone_trip_best(Solution *s, int customer) {
    double best_cost = INF;
    int best_trip_idx = -1; // find the best existing trip
    int best_pos = -1; // find the best position in that trip

    for (int t = 0; t < s->trip_count; t++) { 
        DroneTrip *dt = &s->trips[t];

        if (dt->node_count >= MAX_TRIP_NODES) continue;

        for (int pos = 0; pos <= dt->node_count; pos++) {
            Solution temp = *s;
            DroneTrip *tmp = &temp.trips[t]; //copy of trip t

            for (int k = tmp->node_count; k > pos; k--) {
                tmp->nodes[k] = tmp->nodes[k - 1]; // shift all nodes after pos to the right
            }
            tmp->nodes[pos] = customer; //insert customer to the empty slot (pos)
            tmp->node_count++;

            if (!basic_drone_trip_feasible(tmp)) continue; // if not feasible continue

            Evaluation ev = evaluate_solution(&temp); 
            if (ev.feasible && ev.cost < best_cost) {
                best_cost = ev.cost;
                best_trip_idx = t; // new best trip
                best_pos = pos; // new best position of new best trip
            }
        }
    }

    if (best_trip_idx >= 0) { // finally modify the trip according to best cost
        DroneTrip *dt = &s->trips[best_trip_idx];
        for (int k = dt->node_count; k > best_pos; k--) {
            dt->nodes[k] = dt->nodes[k - 1];
        }
        dt->nodes[best_pos] = customer;
        dt->node_count++;
        return 1;
    }

    return 0;
}

/*
Best overall insertion:
    1. Try truck insertion
    2. Try existing drone trip insertion
    3. Try new drone trip
    4. Select the option with best evaluated makespan
*/
static void insert_best_overall(Solution *s, int customer) {
    Solution best_sol;
    Evaluation best_ev;
    best_ev.cost = INF;
    best_ev.feasible = 0;

    /* Truck option */
    for (int pos = 1; pos < s->truck.length; pos++) {
        Solution temp = *s;
        insert_truck_position(&temp, pos, customer);
        Evaluation ev = evaluate_solution(&temp);
        if (ev.feasible && ev.cost < best_ev.cost) {
            best_ev = ev;
            best_sol = temp;
        }
    }

    /* Existing drone trip option */
    for (int t = 0; t < s->trip_count; t++) {
        DroneTrip *dt = &s->trips[t];
        if (dt->node_count >= MAX_TRIP_NODES) continue;

        for (int pos = 0; pos <= dt->node_count; pos++) {
            Solution temp = *s;
            DroneTrip *tmp = &temp.trips[t];

            for (int k = tmp->node_count; k > pos; k--) {
                tmp->nodes[k] = tmp->nodes[k - 1];
            }
            tmp->nodes[pos] = customer;
            tmp->node_count++;

            if (!basic_drone_trip_feasible(tmp)) continue;

            Evaluation ev = evaluate_solution(&temp);
            if (ev.feasible && ev.cost < best_ev.cost) {
                best_ev = ev;
                best_sol = temp;
            }
        }
    }

    /* New drone trip option */
    for (int lp = 0; lp < s->truck.length - 1; lp++) {
        for (int rp = lp + 1; rp < s->truck.length; rp++) {
            DroneTrip candidate_trip;
            if (!build_single_customer_drone_trip(s, customer, lp, rp, &candidate_trip)) continue;

            Solution temp = *s;
            temp.trips[temp.trip_count++] = candidate_trip;

            Evaluation ev = evaluate_solution(&temp);
            if (ev.feasible && ev.cost < best_ev.cost) {
                best_ev = ev;
                best_sol = temp;
            }
        }
    }

    if (best_ev.feasible) {
        *s = best_sol;
    } else {
        /* Fallback should almost always be feasible */
        insert_truck_best(s, customer);
    }
}

/* ========================= DESTROY OPERATORS ========================= */

static int target_remove_count(void) { //This helper decides how many customers to pluck out
    int c = (int)(REMOVE_FRAC * N);
    if (c < REMOVE_MIN) c = REMOVE_MIN;
    if (c > N / 2) c = N / 2; // don't remove more than fifty percent of the nodes
    if (c < 1) c = 1;
    return c;
}

static void destroy_random_truck_removal(Solution *s) {
    int count = target_remove_count();

    for (int k = 0; k < count; k++) {
        if (s->truck.length <= 3) break;

        int pos = rand_int(1, s->truck.length - 2); //select a random position
        int c = s->truck.nodes[pos];

        add_removed(c); 
        remove_truck_position(s, pos);
    }
}

static void destroy_worst_truck_removal(Solution *s) { //identifies the "most expensive" stops
    int count = target_remove_count();

    for (int k = 0; k < count; k++) {
        if (s->truck.length <= 3) break;

        double best_saving = -INF;
        int best_pos = -1;

        for (int pos = 1; pos < s->truck.length - 1; pos++) {
            int a = s->truck.nodes[pos - 1];
            int c = s->truck.nodes[pos];
            int b = s->truck.nodes[pos + 1];
            // how much time the truck would gain if it skipped that customer
            double saving = truck_time[a][c] + truck_time[c][b] - truck_time[a][b]
                            + node_data[c].service_truck;

            if (saving > best_saving) {
                best_saving = saving;
                best_pos = pos;
            }
        }

        if (best_pos >= 0) {
            int c = s->truck.nodes[best_pos];
            add_removed(c);
            remove_truck_position(s, best_pos);
        }
    }
}

static void destroy_segment_removal(Solution *s) {
    if (s->truck.length <= 4) return;

    int count = target_remove_count();
    int start = rand_int(1, s->truck.length - 2); // random start point for the segment removal

    for (int k = 0; k < count; k++) {
        if (start >= s->truck.length - 1) break;

        int c = s->truck.nodes[start];
        add_removed(c);
        remove_truck_position(s, start);
    }
}

static void destroy_drone_trip_removal(Solution *s) {
    if (s->trip_count <= 0) {
        destroy_random_truck_removal(s);  // if there is no drone trip select default destroy operator
        return;
    }

    int remove_trips = rand_int(1, 1 + s->trip_count / 4); // random number to decide how many trips will be removed
    if (remove_trips > s->trip_count) remove_trips = s->trip_count; // can't be more than trip count

    for (int x = 0; x < remove_trips; x++) {
        if (s->trip_count <= 0) break;

        int idx = rand_int(0, s->trip_count - 1); // random trip index
        DroneTrip *dt = &s->trips[idx];

        for (int k = 0; k < dt->node_count; k++) { // remove every node in this trip
            add_removed(dt->nodes[k]);
        }

        remove_drone_trip(s, idx);
    }
}

/*
Related removal:
    Pick a seed customer, then remove nearby truck customers.
*/
static void destroy_related_removal(Solution *s) {
    if (s->truck.length <= 3) return;

    int count = target_remove_count();
    int seed_pos = rand_int(1, s->truck.length - 2); // random seed customer
    int seed = s->truck.nodes[seed_pos]; 

    for (int k = 0; k < count; k++) {
        if (s->truck.length <= 3) break;

        double best_dist = INF;
        int best_pos = -1;

        for (int pos = 1; pos < s->truck.length - 1; pos++) {
            int c = s->truck.nodes[pos];
            double d = euclidean(seed, c); // calculate the euclidean distance between seed and customer

            if (d < best_dist) { // select closest customer to the seed
                best_dist = d;
                best_pos = pos;
            }
        }

        if (best_pos >= 0) {
            int c = s->truck.nodes[best_pos];
            add_removed(c);
            remove_truck_position(s, best_pos);
        }
    }
}

static void destroy_apply(Solution *s, int op) { //This is a simple switch statement that acts as the interface
    switch (op) {
        case 0: destroy_random_truck_removal(s); break; //default
        case 1: destroy_worst_truck_removal(s); break;
        case 2: destroy_segment_removal(s); break;
        case 3: destroy_drone_trip_removal(s); break;
        case 4: destroy_related_removal(s); break;
        default: destroy_random_truck_removal(s); break;
    }
}

/* ========================= REPAIR OPERATORS ========================= */

static void repair_truck_only(Solution *s) { // a basic solution only uses truck route
    while (removed_count > 0) {
        int c = pop_removed();
        insert_truck_best(s, c);
    }
}

static void repair_drone_first(Solution *s) { //This maximizes drone utilization
    while (removed_count > 0) {
        int c = pop_removed();

        if (insert_into_existing_drone_trip_best(s, c)) continue;
        if (insert_drone_best_new_trip(s, c)) continue;

        insert_truck_best(s, c); // if drone is not feasible insert truck best
    }
}

static void repair_greedy_best(Solution *s) { //it just picks whichever specific placement adds the least amount of time
    while (removed_count > 0) {
        int c = pop_removed();
        insert_best_overall(s, c);
    }
}

/*
Regret-2:
    For each removed customer, compute best and second best truck insertion.
    Insert the customer with largest regret.
    Then use best-overall placement for that selected customer.
*/
static void repair_regret2(Solution *s) {
    while (removed_count > 0) {
        double best_regret = -INF;
        int best_index = removed_count - 1;

        for (int idx = 0; idx < removed_count; idx++) {
            int c = removed_customers[idx];

            double best1 = INF;
            double best2 = INF;

            for (int pos = 1; pos < s->truck.length; pos++) {
                double d = truck_insertion_delta(s, c, pos); // calculate the cost

                if (d < best1) { //For each customer, it finds the two cheapest spots on the truck route
                    best2 = best1;
                    best1 = d;
                } else if (d < best2) {
                    best2 = d;
                }
            }

            double regret = best2 - best1; 
            if (regret > best_regret) { //It picks the customer with the largest gap
                best_regret = regret;
                best_index = idx;
            }
        }

        int c = removed_customers[best_index];
        removed_customers[best_index] = removed_customers[removed_count - 1];
        removed_count--;

        insert_best_overall(s, c);
    }
}

static void repair_apply(Solution *s, int op) {
    switch (op) {
        case 0: repair_truck_only(s); break;
        case 1: repair_drone_first(s); break;
        case 2: repair_greedy_best(s); break; // default
        case 3: repair_regret2(s); break;
        default: repair_greedy_best(s); break;
    }
}

/* ========================= ALNS OPERATOR SELECTION ========================= */

static void init_operator_weights(void) { //resets the memory of the algorithm
    for (int i = 0; i < NUM_DESTROY; i++) {
        destroy_weight[i] = 1.0;
        destroy_score[i] = 0.0;
        destroy_use[i] = 0;
    }

    for (int i = 0; i < NUM_REPAIR; i++) {
        repair_weight[i] = 1.0;
        repair_score[i] = 0.0;
        repair_use[i] = 0;
    }
}

static int roulette_select(const double *w, int n) {//standard Roulette Wheel Selection algorithm
    double total = 0.0;

    for (int i = 0; i < n; i++) { //calculates the total weight of all operators
        total += w[i];
    }

    if (total <= 0.0) return rand_int(0, n - 1);

    double r = rand01() * total; //calculates a random floating-point value (0 <= r < total)
    double acc = 0.0;

    for (int i = 0; i < n; i++) {
        acc += w[i];
        if (acc >= r) return i;
    }

    return n - 1;
}

static void update_operator_weights(void) {
    for (int i = 0; i < NUM_DESTROY; i++) {
        if (destroy_use[i] > 0) {
            double avg = destroy_score[i] / destroy_use[i]; // average of destroy operator
            destroy_weight[i] = (1.0 - WEIGHT_REACT) * destroy_weight[i] + WEIGHT_REACT * avg; //Exponential Moving Average
        }
        destroy_score[i] = 0.0; 
        destroy_use[i] = 0;

        if (destroy_weight[i] < 0.1) destroy_weight[i] = 0.1;
    }

    for (int i = 0; i < NUM_REPAIR; i++) {
        if (repair_use[i] > 0) {
            double avg = repair_score[i] / repair_use[i];// average of repair operator
            repair_weight[i] = (1.0 - WEIGHT_REACT) * repair_weight[i] + WEIGHT_REACT * avg;//Exponential Moving Average
        }
        repair_score[i] = 0.0;
        repair_use[i] = 0;

        if (repair_weight[i] < 0.1) repair_weight[i] = 0.1;
    }
}

static int accept_solution(double new_cost, double old_cost, double temp) {
    if (new_cost < old_cost) return 1; //accept if better 
    if (temp <= EPS) return 0;

    double p = exp((old_cost - new_cost) / temp); //accept based on probability
    return rand01() < p; // to avoid stuck in local optima
}

/* ========================= ALNS MAIN ========================= */

static Solution alns_optimize(void) {
    init_operator_weights();

    Solution current = create_initial_solution();
    Evaluation cur_eval = evaluate_solution(&current);

    if (!cur_eval.feasible) {   //If the truck-only route is somehow impossible, the program quits immediately
        fprintf(stderr, "Initial solution infeasible: %s\n", cur_eval.reason);
        exit(EXIT_FAILURE);
    }

    Solution best = current;
    Evaluation best_eval = cur_eval;

    double temp = INIT_TEMP;  //initial temperature = 1000.0

    for (int iter = 1; iter <= MAX_ITER; iter++) { //runs 30,000 times
        reset_removed();

        int d_op = roulette_select(destroy_weight, NUM_DESTROY); // selects a destroy operator
        int r_op = roulette_select(repair_weight, NUM_REPAIR); // selects a repair operator

        destroy_use[d_op]++; // increase the counters
        repair_use[r_op]++;

        Solution candidate = copy_solution(&current); // copy current solution to modify it

        destroy_apply(&candidate, d_op); // apply selected destroy and repair operators in order
        repair_apply(&candidate, r_op);

        Evaluation cand_eval = evaluate_solution(&candidate);

        double reward = REWARD_REJECT; // 0.5

        if (cand_eval.feasible && accept_solution(cand_eval.cost, cur_eval.cost, temp)) {
            if (cand_eval.cost < best_eval.cost - EPS) { // if better then the best
                reward = REWARD_BEST; // 30.0
                best = candidate;
                best_eval = cand_eval;
            } else if (cand_eval.cost < cur_eval.cost - EPS) { // not better than the best but better than current
                reward = REWARD_IMPROVE; // 15.0
            } else {
                reward = REWARD_ACCEPT; // 5.0
            }

            current = candidate; // new current
            cur_eval = cand_eval;
        }

        destroy_score[d_op] += reward; // update the scores of used operators
        repair_score[r_op] += reward;

        temp *= COOLING_RATE; // decrease the temperature by 0.05% every step

        if (iter % 100 == 0) { // for every 100 iterations adjusts the roulette wheel slices for the next round
            update_operator_weights();
        }

        if (iter % 1000 == 0) { //prints a status report for every 1000 iterations
            printf("Iter %6d | Best %.4f | Current %.4f | Temp %.4f\n",
                   iter, best_eval.cost, cur_eval.cost, temp);
        }
    }

    return best; //finally function returns the best solution it ever encountered during the entire process
}

/* ========================= PRINTING ========================= */

static void print_solution(Solution *s) {
    Evaluation ev = evaluate_solution(s);

    printf("\n===============================================================================\n");
    printf("FINAL BEST SOLUTION\n");
    printf("===============================================================================\n");

    printf("Feasible: %s\n", ev.feasible ? "YES" : "NO");
    printf("Reason: %s\n", ev.reason);
    printf("Makespan: %.6f\n", ev.cost);

    printf("\nTruck route:\n");
    for (int i = 0; i < s->truck.length; i++) {
        printf("%d", s->truck.nodes[i]);
        if (i + 1 < s->truck.length) printf(" -> ");
    }
    printf("\n");

    printf("\nDrone trips: %d\n", s->trip_count);

    for (int t = 0; t < s->trip_count; t++) {
        DroneTrip *dt = &s->trips[t];

        printf("Trip %3d | launch %d | customers: ", t + 1, dt->launch);

        for (int k = 0; k < dt->node_count; k++) {
            printf("%d", dt->nodes[k]);
            if (k + 1 < dt->node_count) printf(" -> ");
        }

        printf(" | retrieve %d", dt->retrieve);
        printf(" | launch_time %.3f", dt->launch_time);
        printf(" | drone_arrival %.3f", dt->drone_arrival_retrieve);
        printf(" | retrieve_time %.3f", dt->retrieve_time);
        printf(" | hover %.3f", dt->hover_time);
        printf(" | energy %.3f", dt->energy_total);
        printf("\n");
    }

    printf("\nFinal destroy weights:\n");
    for (int i = 0; i < NUM_DESTROY; i++) {
        printf("D%d = %.3f  ", i, destroy_weight[i]);
    }
    printf("\n");

    printf("Final repair weights:\n");
    for (int i = 0; i < NUM_REPAIR; i++) {
        printf("R%d = %.3f  ", i, repair_weight[i]);
    }
    printf("\n");

    printf("===============================================================================\n");
}

static void print_help(const char *prog) {
    printf("Usage:\n");
    printf("  %s instance.txt\n\n", prog);
    printf("Compile:\n");
    printf("  gcc mtsp_md_final.c -O2 -Wall -Wextra -lm -o mtsp_md_final\n\n");
    printf("Input format:\n");
    printf("  N R Q THETA ALPHA DRONE_WEIGHT TRUCK_SPEED DRONE_SPEED\n");
    printf("  x0 y0 demand0 serviceTruck0 serviceDrone0\n");
    printf("  ...\n");
    printf("  xN yN demandN serviceTruckN serviceDroneN\n");
}

/* ========================= MAIN ========================= */

int main(int argc, char **argv) {
    if (argc < 2) {
        print_help(argv[0]);
        return 1;
    }

    srand((unsigned int)time(NULL));

    load_instance(argv[1]);

    printf("Loaded instance with N=%d customers, R=%d drones.\n", N, R);
    printf("Q=%.3f THETA=%.3f ALPHA=%.3f DRONE_WEIGHT=%.3f TRUCK_SPEED=%.3f DRONE_SPEED=%.3f\n",
           Q, THETA, ALPHA, DRONE_WEIGHT, TRUCK_SPEED, DRONE_SPEED);

    Solution best = alns_optimize();

    print_solution(&best);

    return 0;
}
