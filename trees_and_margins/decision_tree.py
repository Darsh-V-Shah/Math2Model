import numpy as np
import pandas as pd
from itertools import combinations


#Fixed Dataset Generation
rng = np.random.default_rng(42)
n = 100

outlook = rng.choice(["Sunny", "Cloudy", "Rainy"], size=n, p=[0.36, 0.32, 0.32])
temperature = rng.integers(15, 36, size=n)
humidity = rng.integers(30, 96, size=n)
wind = rng.choice(["Weak", "Strong"], size=n, p=[0.62, 0.38])

# Synthetic underlying rule with a small amount of label noise.
# This creates learnable patterns without making the dataset perfectly deterministic.
play_yes = (
    ((outlook == "Cloudy") & (humidity < 88))
    | ((outlook == "Sunny") & (humidity < 72) & (temperature >= 18))
    | ((outlook == "Rainy") & (wind == "Weak") & (humidity < 82))
    | ((temperature >= 29) & (humidity < 65) & (wind == "Weak"))
)
labels = np.where(play_yes, "Yes", "No")

#Flip 8 labels to introduce realistic classification noise.
flip_idx = rng.choice(n, size=8, replace=False)
labels[flip_idx] = np.where(labels[flip_idx] == "Yes", "No", "Yes")

df = pd.DataFrame({
    "Outlook": outlook,
    "Temperature": temperature,
    "Humidity": humidity,
    "Wind": wind,
    "Play": labels
})

print("Dataset shape:", df.shape)

X = df[[
    "Outlook",
    "Temperature",
    "Humidity",
    "Wind"
]].to_numpy()
y = df["Play"].to_numpy()

#Stratified Train - Test Split (80-20)
train_indices = []
test_indices = []
classes = np.unique(y)

for class_label in classes:
    class_indices = np.where(y == class_label)[0]
    rng.shuffle(class_indices) # Shuffle indices
    split_point = int(round(0.8 * len(class_indices)))# Allocate 80% to training
    train_indices.extend(class_indices[:split_point])
    test_indices.extend(class_indices[split_point:])
train_indices = np.array(train_indices)
test_indices = np.array(test_indices)
#Shuffling once again
rng.shuffle(train_indices)
rng.shuffle(test_indices)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]


#Gini Impurity
def gini_impurity(y):
    # Find the unique classes and their counts
    classes, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)     #Probability of that class
    squared_probabilities = probabilities ** 2

    # Calculate Gini impurity using the formula : 1 - ∑(Pk)²
    gini = 1 - np.sum(squared_probabilities)
    return gini

#Weighted Gini Split
def weighted_gini(y_left, y_right):
    total_samples = len(y_left) + len(y_right)
    # Calculate the proportion of samples in each child
    weight_left = len(y_left) / total_samples
    weight_right = len(y_right) / total_samples
    # Calculate the impurity of each child
    gini_left = gini_impurity(y_left)
    gini_right = gini_impurity(y_right)
    # Calculate weighted impurity
    split_gini = ( weight_left * gini_left + weight_right * gini_right )

    return split_gini

#Split Numerical Thresholds
def generate_thresholds(feature_values):
    unique_values = np.sort(np.unique(feature_values))
    thresholds = (unique_values[:-1] + unique_values[1:]) / 2   #Midpoint of consecutive values

    return thresholds
#Split Categorical Thresholds
def generate_categorical_splits(feature_values):
    categories = np.sort(np.unique(feature_values))
    # Cannot split a feature with fewer than 2 categories
    if len(categories) < 2:
        return []
    first_category = categories[0]  # Fix the first category in the left group
    remaining_categories = categories[1:]
    splits = []

    # Generate every subset of the remaining categories,
    # except the subset containing all remaining categories
    for r in range(len(remaining_categories)):
        for combination in combinations(remaining_categories, r):
            left_categories = [first_category] + list(combination)
            right_categories = [
                category
                for category in categories
                if category not in left_categories
            ]
            splits.append((left_categories, right_categories))

    return splits

#Finding the best split for node
def find_best_split(X, y):
    feature_names = ["Outlook", "Temperature", "Humidity", "Wind"]
    best_split = None
    best_gini = float("inf")

    # Examine every feature
    for feature_index in range(X.shape[1]):
        feature_name = feature_names[feature_index]
        #Case 1: Numerical Data
        if feature_name in ["Temperature", "Humidity"]:
            feature_values = X[:, feature_index].astype(float)
            # Generate possible thresholds
            thresholds = generate_thresholds(feature_values)
            # Evaluate every threshold
            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = feature_values > threshold

                y_left = y[left_mask]
                y_right = y[right_mask]

                score = weighted_gini(y_left, y_right)

                # Update best split if this is better
                if score < best_gini:
                    best_gini = score
                    best_split = {
                        "feature": feature_name,
                        "feature_index": feature_index,
                        "type": "numerical",
                        "threshold": threshold,
                        "gini": score,
                        "left_mask": left_mask,
                        "right_mask": right_mask
                    }

        #Case 2: Categorical Data
        else:
            feature_values = X[:, feature_index]
            # Generate possible category partitions
            categorical_splits = generate_categorical_splits(
                feature_values
            )
            # Evaluate every partition
            for left_categories, right_categories in categorical_splits:
                left_mask = np.isin(
                    feature_values,
                    left_categories
                )
                right_mask = ~left_mask

                y_left = y[left_mask]
                y_right = y[right_mask]

                score = weighted_gini(y_left, y_right)
                # Update best split if this is better
                if score < best_gini:
                    best_gini = score
                    best_split = {
                        "feature": feature_name,
                        "feature_index": feature_index,
                        "type": "categorical",
                        "left_categories": left_categories,
                        "right_categories": right_categories,
                        "gini": score,
                        "left_mask": left_mask,
                        "right_mask": right_mask
                    }

    return best_split

def majority_class(y):
    classes, counts = np.unique(y, return_counts=True)
    return classes[np.argmax(counts)]


def build_tree(X, y, depth=0, max_depth=5):

    prediction = majority_class(y)

    #Base Cases
    # Condition 1: Pure node
    if gini_impurity(y) == 0:
        return {
            "is_leaf": True,
            "prediction": prediction
        }
    # Condition 2: Maximum depth reached
    if depth >= max_depth:
        return {
            "is_leaf": True,
            "prediction": prediction
        }

    #Best Split
    best_split = find_best_split(X, y)
    # Condition 3: No valid split exists
    if best_split is None:
        return {
            "is_leaf": True,
            "prediction": prediction
        }

    #Split the dataset
    left_mask = best_split["left_mask"]
    right_mask = best_split["right_mask"]

    X_left = X[left_mask]
    y_left = y[left_mask]
    X_right = X[right_mask]
    y_right = y[right_mask]

    #Recursively build the tree
    left_subtree = build_tree(X_left, y_left, depth + 1, max_depth)
    right_subtree = build_tree(X_right, y_right, depth + 1,max_depth )

    return {
        "is_leaf": False,
        "feature": best_split["feature"],
        "feature_index": best_split["feature_index"],
        "type": best_split["type"],
        "threshold": best_split.get("threshold"),
        "left_categories": best_split.get("left_categories"),
        "right_categories": best_split.get("right_categories"),
        "gini": best_split["gini"],
        "left": left_subtree,
        "right": right_subtree
    }


def predict_sample(tree, sample):
    # Start at the root
    node = tree
    # Traverse until we reach a leaf
    while not node["is_leaf"]:
        feature_index = node["feature_index"]
        feature_value = sample[feature_index]
        # Case 1: Numerical feature
        if node["type"] == "numerical":
            threshold = node["threshold"]
            if float(feature_value) <= threshold:
                node = node["left"]
            else:
                node = node["right"]
        # Case 2: Categorical feature
        else:
            left_categories = node["left_categories"]
            if feature_value in left_categories:
                node = node["left"]
            else:
                node = node["right"]
    return node["prediction"]


def predict(tree, X):
    predictions = []
    for sample in X:
        prediction = predict_sample(tree, sample)
        predictions.append(prediction)
    return np.array(predictions)

#AI Generated code for  IF ELSE Statements
def print_rules(node, conditions=None):
    if conditions is None:
        conditions = []
    # If we reach a leaf, print the accumulated rule
    if node["is_leaf"]:
        print("IF", " AND ".join(conditions) if conditions else "TRUE")
        print("THEN Play =", node["prediction"])
        print("-" * 60)
        return
    feature = node["feature"]
    # Construct left and right conditions
    if node["type"] == "numerical":
        threshold = node["threshold"]
        left_condition = (
            f"{feature} <= {threshold:.2f}"
        )
        right_condition = (
            f"{feature} > {threshold:.2f}"
        )
    else:
        categories = node["left_categories"]
        left_condition = (
            f"{feature} in {categories}"
        )
        right_condition = (
            f"{feature} not in {categories}"
        )
    # Explore left subtree
    print_rules(
        node["left"],
        conditions + [left_condition]
    )
    # Explore right subtree
    print_rules(
        node["right"],
        conditions + [right_condition]
    )

#AI Generated Code for Tree Visualizer
def print_tree(node, prefix="", branch="ROOT", is_last=True):
    # Determine the connector for the current branch
    if branch == "ROOT":
        connector = ""
    else:
        connector = "└── " if is_last else "├── "
    # Case 1: We have reached a leaf
    if node["is_leaf"]:
        print(
            prefix + connector +
            f"{branch}: PREDICTION = {node['prediction']}"
        )
        return
    # Case 2: We are at an internal node
    feature = node["feature"]
    # Construct the splitting condition
    if node["type"] == "numerical":
        condition = (
            f"{feature} <= {node['threshold']:.2f}?"
        )
    else:
        categories = node["left_categories"]
        condition = (
            f"{feature} in {categories}?"
        )
    print(prefix + connector + f"{branch}: {condition}")
    # Prepare indentation for child nodes
    extension = "" if branch == "ROOT" else (
        "    " if is_last else "│   "
    )
    child_prefix = prefix + extension
    # Recursively display left subtree (TRUE)
    print_tree(
        node["left"],
        child_prefix,
        "TRUE",
        False
    )
    # Recursively display right subtree (FALSE)
    print_tree(
        node["right"],
        child_prefix,
        "FALSE",
        True
    )


def accuracy(tree, X_test, y_test):
    y_pred = predict(tree, X_test)
    accuracy = np.mean(y_pred == y_test)
    return accuracy

tree = build_tree(X_train, y_train, max_depth=3)
print(predict_sample(tree, np.array(["Sunny",28,60,"Weak"])))

train_accuracy = accuracy(tree, X_train, y_train)
test_accuracy = accuracy(tree, X_test, y_test)
print("Train Accuracy:", train_accuracy * 100, "%")
print("Test Accuracy:", test_accuracy * 100, "%")
print_rules(tree)
