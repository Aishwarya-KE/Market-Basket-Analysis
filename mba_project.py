import pandas as pd

# 1) Load datasets
orders = pd.read_csv("orders.csv")
order_products = pd.read_csv("order_products__prior.csv")
products = pd.read_csv("products.csv")

print("Loaded:",
      "orders", orders.shape,
      "order_products", order_products.shape,
      "products", products.shape)

# 2) Sample orders first (IMPORTANT for speed)
# Take first 10,000 orders for demo
sample_orders = orders.loc[orders["order_id"] <= 10000, ["order_id"]]

# 3) Filter order_products to only those sampled orders
order_products_small = order_products[order_products["order_id"].isin(sample_orders["order_id"])]

# 4) Merge with products to get product_name
data = order_products_small.merge(products[["product_id", "product_name"]], on="product_id")

# Keep only what we need
data = data[["order_id", "product_name"]]

print("\nSample transaction rows:", data.shape)
print(data.head(10))
print("\nUnique orders:", data["order_id"].nunique())
print("Unique products:", data["product_name"].nunique())
# 5) Create basket matrix
basket = (
    data
    .groupby(['order_id', 'product_name'])['product_name']
    .count()
    .unstack()
    .fillna(0)
)

# Convert counts to 0/1
basket = (basket > 0).astype(int)

print("\nBasket matrix shape:", basket.shape)
print(basket.head())
# Remove rare items
item_counts = basket.sum(axis=0)

basket_filtered = basket.loc[:, item_counts >= 50]

print("\nBasket matrix shape:", basket.shape)
print("Filtered basket shape:", basket_filtered.shape)
from mlxtend.frequent_patterns import apriori, association_rules

# Run Apriori
frequent_items = apriori(
    basket_filtered,
    min_support=0.01,
    use_colnames=True
)

print("\nFrequent Itemsets:")
print(frequent_items.head())

# Generate association rules
rules = association_rules(
    frequent_items,
    metric="confidence",
    min_threshold=0.3
)

print("\nAssociation Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head())