import csv
import random
import numpy as np

    ## we have n customers, coordinates and demands are given
    ## locate m facilities
    ## facilities have infinite capacity, when you assign to a customer it satisfies the demand fully
    ## cij given : cost of transporting 1 unit per 1 distance from facility i to customer j
    ## objective : find the optimum locations that minimizes the total cost

    ## parameters : 
    ## hj : demand of customer j
    ## cij : transportation cost from facility i to customer j / unit.distance
    ## aj: coordinates of customer j

    ## decision variables :
    ## xi = (x1i, x2i) coordinates of facility i
    ## yij = assigning binary variable

    ## objective function : sum ij (yij. cij. d(xi,aj))

    ## output : facilities' final locations and their assigned customers,
    ## and the objective function value, 2D graph that shows customer and facility locations

    # Initialize an empty list to store the cost matrix

    # Open and read the CSV file
unit_transportation_cost_matrix = []
with open("costs_11.csv", newline="") as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            # Convert each entry to float and add to the matrix
            unit_transportation_cost_matrix.append([float(value) for value in row])

    # Initialize an empty list to store the demand matrix
customer_demands = []
    # Open and read the CSV file
with open("demand_11.csv", newline="") as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            customer_demands.append(float(row[0]))  # Convert to float

    # Initialize an empty list to store coordinates
customer_locations = []

    # Open and read the CSV file
with open("coordinates_11.csv", newline="") as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            # Convert x and y to float and store as a list (x, y)
            customer_locations.append([float(row[0]), float(row[1])])


## initialization part

n = len(customer_locations) # number of customers
m = 50

# create a dictionary to hold key value pairs
facility_locations = {}
# create a dictionary to store assignment (key = customer index, value = facility index)
customers_and_facilities = {}

def euclidian_distance_finder(point1, point2):
    return ((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2) ** 0.5

for j in range(n):
      # assign customer j to a random facility between 0 and m-1
      customers_and_facilities[j] = random.randint(0, m-1) # key (customer index) : value (facility index)

# find the optimal location for a single facility when set of customers and their weights are given
def weiszfelds_algorithm(weights:np.ndarray,cuslocs:np.ndarray):
    if cuslocs.shape[0] == 0:
        return np.array([0.0, 0.0])
    #initialization
    x_new = np.dot(weights, cuslocs[:, 0]) / np.sum(weights)
    y_new = np.dot(weights, cuslocs[:, 1]) / np.sum(weights)
    x = np.inf
    y = np.inf
    e = 1e-6

    while np.sqrt((x_new - x)**2 + (y_new - y)**2) > e:

        x = x_new
        y = y_new

        current_loc = np.array([x, y]) 
        diff_vectors = current_loc - cuslocs
        distances = np.linalg.norm(diff_vectors, axis=1)
        safe_distances = np.fmax(distances, e)
        weighted_inv_distances = weights / safe_distances

        x_new = np.dot(weighted_inv_distances, cuslocs[:, 0]) / np.sum(weighted_inv_distances)
        y_new = np.dot(weighted_inv_distances, cuslocs[:, 1]) / np.sum(weighted_inv_distances) 

    return np.array([x_new,y_new])


# locate the facilities based on the customers associated with it
def update_facility_locations():
    global facility_locations
    # get all the customers that are assigned to facility k
    # add their coordinates and their weights in a list
    for k in range(m):
        customer_coordinates = []
        customer_weights = []
        for c, f in customers_and_facilities.items():
            if f == k:
                customer_coordinates.append(customer_locations[c])
                customer_weights.append(customer_demands[c] * unit_transportation_cost_matrix[k][c])

        # if there are no customers assigned to a facility
        if len(customer_coordinates) == 0:
            # Keep its old location, or set to [0,0] if it doesn't exist
            if k not in facility_locations:
                facility_locations[k] = np.array([0.0, 0.0]) # Default location
            continue # Go to the next facility

        # give the necessary parameters to the weiszfeld function
        weights_np = np.array(customer_weights)
        cuslocs_np = np.array(customer_coordinates)
        # run the weiszfeld function
        location_of_facility_k = weiszfelds_algorithm(weights=weights_np, cuslocs=cuslocs_np)
        # add them to the dictionary
        facility_locations[k] = location_of_facility_k


# assign customers to the facilities that yields smallest cost.distance
def assign_customers_to_facilities():
    assignments_changed = False # signal the algorithm
    # iterate over customers in the dictionary
    for j in customers_and_facilities:
        min_cost = 1e9 # set min cost to big M initially
        best_facility_index = 0 # set best facility to 0 initially
        for i in range(m): # iterate over the facilities
            cost = customer_demands[j] * unit_transportation_cost_matrix[i][j] * euclidian_distance_finder(customer_locations[j], facility_locations[i]) # calculate the cost
            if cost < min_cost: # when we get a smaller cost update the min_cost
                min_cost = cost
                best_facility_index = i # update the best facility for the customer
        if customers_and_facilities[j] != best_facility_index:
            assignments_changed = True
        customers_and_facilities[j] = best_facility_index # update the dictionary that holds the assignments
    return assignments_changed

# calculate the total cost via this
def calculate_total_cost():
    total_cost = 0
    for j,i in customers_and_facilities.items():
        total_cost += euclidian_distance_finder(customer_locations[j], facility_locations[i]) * customer_demands[j] * unit_transportation_cost_matrix[i][j]
    return total_cost

# run ala heuristic (the main function)
def run_ala():
    global customers_and_facilities, facility_locations
    # we first locate the facilities
    update_facility_locations()
    max_iterations = 100
    for i in range(max_iterations):
        # allocation step
        assignments_changed = assign_customers_to_facilities()
        # location step
        update_facility_locations()
        if not assignments_changed:
            print(f"converged after {i+1} iterations ")
            break
    return calculate_total_cost()
print(f"running ala heuristic ")
print(f"customers {n}, facilities {m}")
num_trials = 10
all_costs = []
best_cost = float("inf")

for trial in range(num_trials):
    # randomly allocate customers 
    for j in range(n):
        customers_and_facilities[j] = random.randint(0, m-1)
    
    # clear previous facility locations
    facility_locations = {}
    
    # run the heuristic
    final_cost = run_ala()
    
    all_costs.append(final_cost)
    if final_cost < best_cost:
        best_cost = final_cost

# Report the results
average_cost = sum(all_costs) / num_trials

print("\n" + "="*30)
print(f"ALA Heuristic Results (Part 4)")
print(f"Total Trials: {num_trials}")
print(f"Best Cost: {best_cost:.2f}")
print(f"Average Cost: {average_cost:.2f}")
print("="*30)
    
    

                  
      


