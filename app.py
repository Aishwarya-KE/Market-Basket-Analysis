import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import networkx as nx

from mlxtend.frequent_patterns import apriori, association_rules
from streamlit_option_menu import option_menu

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(page_title="CartLens • Retail Intelligence", page_icon="🛒", layout="wide")

CUSTOM_CSS = """
<style>
.stApp { background: radial-gradient(circle at 10% 10%, #0b1220 0%, #070b14 45%, #05070f 100%); color: #e9edf5; }
.hero { padding: 18px 22px; border-radius: 18px; background: linear-gradient(135deg, rgba(99,102,241,0.22), rgba(16,185,129,0.18));
        border: 1px solid rgba(255,255,255,0.10); }
.hero h1 { margin: 0; font-size: 34px; }
.hero p { margin: 6px 0 0 0; opacity: 0.85; }
.card { padding: 16px 16px; border-radius: 16px; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.10);
        box-shadow: 0 8px 22px rgba(0,0,0,0.25); }
.badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; background: rgba(99,102,241,0.20);
         border: 1px solid rgba(99,102,241,0.35); margin-right: 8px; }
.kpi { padding: 14px 16px; border-radius: 16px; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.10); }
.kpi .label { font-size: 12px; opacity: 0.8; }
.kpi .value { font-size: 22px; font-weight: 700; margin-top: 2px; }
[data-testid="stDataFrame"] { background: rgba(255,255,255,0.02) !important; border-radius: 14px; border: 1px solid rgba(255,255,255,0.10); }
.stButton button { border-radius: 12px; border: 1px solid rgba(255,255,255,0.18);
                   background: linear-gradient(135deg, rgba(99,102,241,0.70), rgba(16,185,129,0.60));
                   color: white; font-weight: 600; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =========================================================
# HELPERS
# =========================================================
def set_to_str(x):
    if isinstance(x, (set, frozenset)):
        return ", ".join(sorted(list(x)))
    return x

def make_displayable(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            out[col] = out[col].apply(set_to_str)
    return out

def action_label(conf, lift, sup):
    if lift >= 3 and conf >= 0.35:
        return "🔥 Bundle + keep together (very strong)"
    if lift >= 2 and conf >= 0.30:
        return "✅ Checkout cross-sell (strong)"
    if sup >= 0.02:
        return "📌 Shelf placement insight (popular combo)"
    return "💡 Targeted promo (niche but meaningful)"

def score_rule(conf, lift):
    return (0.6 * lift) + (0.4 * conf)

# =========================================================
# NETWORK GRAPH
# =========================================================
def build_rule_graph(rules_df, top_edges=60, min_lift=2.0, min_conf=0.3):
    if rules_df is None or rules_df.empty:
        return nx.DiGraph()
    needed = {"antecedents", "consequents", "lift", "confidence", "support"}
    if not needed.issubset(set(rules_df.columns)):
        return nx.DiGraph()

    df = rules_df.copy()
    df = df[(df["lift"] >= min_lift) & (df["confidence"] >= min_conf)].copy()
    if df.empty:
        return nx.DiGraph()

    df = df.sort_values(["score", "lift", "confidence"], ascending=False).head(top_edges)

    G = nx.DiGraph()
    for _, r in df.iterrows():
        for a in list(r["antecedents"]):
            for c in list(r["consequents"]):
                w = float(r["lift"])
                if G.has_edge(a, c):
                    G[a][c]["weight"] = max(G[a][c]["weight"], w)
                else:
                    G.add_edge(a, c, weight=w)
    return G

def draw_rule_graph(G, max_nodes=50):
    if G.number_of_nodes() == 0:
        return None

    if G.number_of_nodes() > max_nodes:
        deg = dict(G.degree())
        keep = sorted(deg, key=deg.get, reverse=True)[:max_nodes]
        G = G.subgraph(keep).copy()

    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, k=0.6, seed=42)

    weights = [G[u][v]["weight"] for u, v in G.edges()]
    if weights:
        w_min, w_max = min(weights), max(weights)
        widths = [1.0 + 3.0 * ((w - w_min) / (w_max - w_min + 1e-9)) for w in weights]
    else:
        widths = 1

    nx.draw_networkx_nodes(G, pos, node_size=600, alpha=0.9)
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.5, arrows=True, arrowsize=14)
    nx.draw_networkx_labels(G, pos, font_size=7)
    plt.title("Association Rule Network")
    plt.axis("off")
    return plt.gcf()

# =========================================================
# OPTIONAL LOGIN
# =========================================================
with st.sidebar:
    st.markdown("### 🔐 Demo Login (Optional)")
    enable_login = st.toggle("Enable login gate", value=False)
    if enable_login and "login_ok" not in st.session_state:
        pwd = st.text_input("Password", type="password", placeholder="try: admin")
        if st.button("Login"):
            if pwd == "admin":
                st.session_state["login_ok"] = True
                st.rerun()
            else:
                st.error("Wrong password.")
        st.stop()

# =========================================================
# DATA (CACHED)
# =========================================================
@st.cache_data
def load_tables():
    orders = pd.read_csv("orders.csv")
    order_products = pd.read_csv("order_products__prior.csv")
    products = pd.read_csv("products.csv")
    aisles = pd.read_csv("aisles.csv")
    departments = pd.read_csv("departments.csv")

    for df in (orders, order_products, products, aisles, departments):
        df.columns = df.columns.str.strip()

    products["aisle_id"] = pd.to_numeric(products["aisle_id"], errors="coerce").astype("Int64")
    products["department_id"] = pd.to_numeric(products["department_id"], errors="coerce").astype("Int64")
    aisles["aisle_id"] = pd.to_numeric(aisles["aisle_id"], errors="coerce").astype("Int64")
    departments["department_id"] = pd.to_numeric(departments["department_id"], errors="coerce").astype("Int64")

    return orders, order_products, products, aisles, departments

@st.cache_data
def build_baskets(max_order_id=30000, min_item_orders=10):
    orders, order_products, products, aisles, departments = load_tables()

    sample_orders = orders.loc[orders["order_id"] <= max_order_id, ["order_id", "order_hour_of_day", "order_dow"]]
    ops = order_products[order_products["order_id"].isin(sample_orders["order_id"])]

    data = ops.merge(
        products[["product_id", "product_name", "aisle_id", "department_id"]],
        on="product_id", how="left"
    ).merge(sample_orders, on="order_id", how="left")

    data = data.merge(aisles[["aisle_id", "aisle"]], on="aisle_id", how="left")
    data = data.merge(departments[["department_id", "department"]], on="department_id", how="left")

    basket = (
        data.groupby(["order_id", "product_name"])["product_name"]
        .count()
        .unstack()
        .fillna(0)
    )
    basket = (basket > 0)  # bool

    item_counts = basket.sum(axis=0)
    basket_filtered = basket.loc[:, item_counts >= min_item_orders]

    return data, basket_filtered

# =========================================================
# RULE MINING (FIXED: association_rules needs singletons!)
# =========================================================
@st.cache_data
def mine_rules(basket_filtered, min_support=0.003, min_conf=0.10):
    fi = apriori(
        basket_filtered,
        min_support=min_support,
        use_colnames=True,
        max_len=3
    )

    empty_rules = pd.DataFrame(columns=["antecedents","consequents","support","confidence","lift","score"])

    if fi is None or fi.empty:
        return fi, empty_rules

    # IMPORTANT: use FULL fi (includes singletons)
    rules = association_rules(fi, metric="confidence", min_threshold=min_conf)

    if rules is None or rules.empty:
        return fi, empty_rules

    # Keep valid rules
    rules = rules[(rules["antecedents"].apply(len) + rules["consequents"].apply(len)) >= 2].copy()
    if rules.empty:
        return fi, empty_rules

    rules["score"] = rules.apply(lambda r: score_rule(r["confidence"], r["lift"]), axis=1)
    rules = rules.sort_values(["score", "lift", "confidence"], ascending=False)

    return fi, rules

# =========================================================
# RECOMMENDER (RULES + FALLBACK)
# =========================================================
def cooccurrence_recommend(cart_items, data, top_n=12):
    cart_items = set(cart_items)
    if len(cart_items) == 0:
        return []

    orders_with_cart = data[data["product_name"].isin(cart_items)]["order_id"].unique()
    if len(orders_with_cart) == 0:
        return []

    pool = data[data["order_id"].isin(orders_with_cart)][["order_id", "product_name"]].copy()
    counts = pool.groupby("product_name")["order_id"].nunique().sort_values(ascending=False)
    counts = counts[~counts.index.isin(cart_items)]

    recs = []
    for item, cnt in counts.head(top_n).items():
        recs.append({
            "Recommendation": item,
            "Why": "Fallback: Customers also bought this with your cart items",
            "Orders Together": int(cnt)
        })
    return recs

def recommend(cart_items, rules_df, data, top_n=12):
    if rules_df is not None and not rules_df.empty:
        needed = {"antecedents", "consequents", "support", "confidence", "lift"}
        if needed.issubset(set(rules_df.columns)):
            cart_items_set = set(cart_items)

            matched = rules_df[rules_df["antecedents"].apply(lambda a: set(a).issubset(cart_items_set))].copy()
            if not matched.empty:
                matched["new_items"] = matched["consequents"].apply(lambda c: list(set(c) - cart_items_set))
                matched = matched[matched["new_items"].apply(len) > 0]

                if not matched.empty:
                    matched = matched.sort_values(["score", "lift", "confidence"], ascending=False)

                    recs, seen = [], set()
                    for _, row in matched.iterrows():
                        for item in row["new_items"]:
                            if item not in seen:
                                recs.append({
                                    "Recommendation": item,
                                    "Why": f"Rule: {set(row['antecedents'])} → {set(row['consequents'])}",
                                    "Support": float(row["support"]),
                                    "Confidence": float(row["confidence"]),
                                    "Lift": float(row["lift"]),
                                    "Suggested Action": action_label(float(row["confidence"]), float(row["lift"]), float(row["support"]))
                                })
                                seen.add(item)
                            if len(recs) >= top_n:
                                return recs

    return cooccurrence_recommend(cart_items, data, top_n=top_n)

# =========================================================
# BUSINESS VIEWS
# =========================================================
def build_bundles(rules_df, min_lift=2.0, min_conf=0.20, top_n=20):
    if rules_df is None or rules_df.empty:
        return pd.DataFrame(columns=["Bundle Items","Support","Confidence","Lift","Score","Action"])
    df = rules_df[(rules_df["lift"] >= min_lift) & (rules_df["confidence"] >= min_conf)].copy()
    if df.empty:
        return pd.DataFrame(columns=["Bundle Items","Support","Confidence","Lift","Score","Action"])
    df = df.sort_values(["score", "lift", "confidence"], ascending=False).head(top_n).copy()
    df["Bundle Items"] = df.apply(lambda r: ", ".join(sorted(list(set(r["antecedents"]) | set(r["consequents"])))), axis=1)
    df["Action"] = df.apply(lambda r: action_label(r["confidence"], r["lift"], r["support"]), axis=1)
    out = df[["Bundle Items","support","confidence","lift","score","Action"]].copy()
    out.columns = ["Bundle Items","Support","Confidence","Lift","Score","Action"]
    return out

def promo_targets(rules_df, high_lift=2.0, low_support=0.02, top_n=25):
    if rules_df is None or rules_df.empty:
        return pd.DataFrame(columns=["antecedents","consequents","support","confidence","lift","Promo Idea"])
    df = rules_df[(rules_df["lift"] >= high_lift) & (rules_df["support"] <= low_support)].copy()
    if df.empty:
        return pd.DataFrame(columns=["antecedents","consequents","support","confidence","lift","Promo Idea"])
    df = df.sort_values(["lift","confidence"], ascending=False).head(top_n)
    df["antecedents"] = df["antecedents"].apply(set_to_str)
    df["consequents"] = df["consequents"].apply(set_to_str)
    df["Promo Idea"] = "Target coupon on consequent when antecedent is in cart"
    return df[["antecedents","consequents","support","confidence","lift","Promo Idea"]]

def shelf_pairs(rules_df, min_support=0.01, top_n=25):
    if rules_df is None or rules_df.empty:
        return pd.DataFrame(columns=["antecedents","consequents","support","confidence","lift","Layout Tip"])
    df = rules_df[rules_df["support"] >= min_support].copy()
    if df.empty:
        return pd.DataFrame(columns=["antecedents","consequents","support","confidence","lift","Layout Tip"])
    df = df.sort_values(["support","lift"], ascending=False).head(top_n)
    df["antecedents"] = df["antecedents"].apply(set_to_str)
    df["consequents"] = df["consequents"].apply(set_to_str)
    df["Layout Tip"] = "Place nearby / same aisle endcap"
    return df[["antecedents","consequents","support","confidence","lift","Layout Tip"]]

def category_popularity(data: pd.DataFrame, top_n=15):
    top_aisle = data["aisle"].value_counts().head(top_n).reset_index()
    top_aisle.columns = ["Aisle", "Count"]
    top_dept = data["department"].value_counts().head(top_n).reset_index()
    top_dept.columns = ["Department", "Count"]
    return top_aisle, top_dept

def time_baskets(data: pd.DataFrame):
    if "order_hour_of_day" not in data.columns:
        return None
    tmp = data.dropna(subset=["order_hour_of_day"]).copy()
    tmp["daypart"] = pd.cut(tmp["order_hour_of_day"], bins=[-1, 10, 16, 23], labels=["Morning", "Afternoon", "Night"])
    top = (
        tmp.groupby(["daypart","product_name"])["order_id"]
        .nunique()
        .reset_index(name="orders_with_item")
        .sort_values(["daypart","orders_with_item"], ascending=[True, False])
    )
    return top.groupby("daypart").head(10)

# =========================================================
# UI HEADER
# =========================================================
topL, topR = st.columns([0.75, 0.25])
with topL:
    st.markdown(
        """
        <div class="hero">
            <span class="badge">Association Rule Mining</span>
            <span class="badge">Explainable Recommender</span>
            <span class="badge">Retail Actions</span>
            <h1>CartLens</h1>
            <p>Market Basket Analysis → Recommendations → Bundles → Promo Targeting → Shelf Insights → Network Graph</p>
        </div>
        """,
        unsafe_allow_html=True
    )
with topR:
    try:
        st.image("logo.png", width=120)
    except Exception:
        pass

st.write("")

# =========================================================
# SIDEBAR NAV + SETTINGS (FIXED SUPPORT RANGE + FORMAT)
# =========================================================
with st.sidebar:
    page = option_menu(
        "Navigation",
        ["Overview", "Visual Analytics", "Rule Explorer", "Recommender", "Bundles", "Promo + Shelf", "Category + Time", "Export"],
        icons=["speedometer2", "bar-chart", "diagram-3", "cart-check", "box-seam", "bullseye", "clock", "download"],
        menu_icon="app-indicator",
        default_index=0,
        styles={
            "container": {"padding": "6px"},
            "icon": {"color": "#aab3ff", "font-size": "18px"},
            "nav-link": {"font-size": "15px", "margin": "4px", "border-radius": "12px"},
            "nav-link-selected": {"background-color": "rgba(99,102,241,0.25)"},
        }
    )

    st.markdown("### ⚙️ Mining Settings (small values)")
    max_order_id = st.slider("Sample orders up to", 2000, 50000, 30000, step=1000)

    min_item_orders = st.slider("Remove items bought in < N orders", 1, 50, 10, step=1)

    min_support = st.slider(
        "Min support",
        min_value=0.001,
        max_value=0.02,
        value=0.003,
        step=0.001,
        format="%.3f"
    )

    min_conf = st.slider(
        "Min confidence",
        min_value=0.05,
        max_value=0.50,
        value=0.10,
        step=0.05
    )

# =========================================================
# LOAD + MINE
# =========================================================
with st.spinner("Preparing baskets..."):
    data, basket_filtered = build_baskets(max_order_id=max_order_id, min_item_orders=min_item_orders)

with st.spinner("Mining itemsets & rules..."):
    fi, rules = mine_rules(basket_filtered, min_support=min_support, min_conf=min_conf)

# KPIs
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f"<div class='kpi'><div class='label'>Orders (sample)</div><div class='value'>{basket_filtered.shape[0]:,}</div></div>", unsafe_allow_html=True)
c2.markdown(f"<div class='kpi'><div class='label'>Items (filtered)</div><div class='value'>{basket_filtered.shape[1]:,}</div></div>", unsafe_allow_html=True)
c3.markdown(f"<div class='kpi'><div class='label'>Frequent itemsets</div><div class='value'>{0 if fi is None else fi.shape[0]:,}</div></div>", unsafe_allow_html=True)
c4.markdown(f"<div class='kpi'><div class='label'>Rules generated</div><div class='value'>{0 if rules is None else rules.shape[0]:,}</div></div>", unsafe_allow_html=True)
st.write("")

# =========================================================
# PAGES
# =========================================================
if page == "Overview":
    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.markdown("<div class='card'><h3>📌 Top Frequent Itemsets</h3></div>", unsafe_allow_html=True)
        if fi is None or fi.empty:
            st.warning("No frequent itemsets found. Lower min support.")
        else:
            fi_view = fi.sort_values("support", ascending=False).head(25).copy()
            fi_view["itemsets"] = fi_view["itemsets"].apply(set_to_str)
            st.dataframe(fi_view, width="stretch")

    with right:
        st.markdown("<div class='card'><h3>🔥 Top Rules (High Score)</h3></div>", unsafe_allow_html=True)
        if rules is None or rules.empty:
            st.warning("No rules found. Lower support/confidence.")
        else:
            top_rules = rules[["antecedents","consequents","support","confidence","lift","score"]].head(25).copy()
            st.dataframe(make_displayable(top_rules), width="stretch")

elif page == "Visual Analytics":
    st.markdown("<div class='card'><h3>📊 Visual Analytics</h3></div>", unsafe_allow_html=True)
    st.write("")

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("<div class='card'><h4>Top Products (by orders)</h4></div>", unsafe_allow_html=True)
        top_items = basket_filtered.sum().sort_values(ascending=False).head(15)
        st.bar_chart(top_items)

    with col2:
        st.markdown("<div class='card'><h4>Lift vs Confidence</h4></div>", unsafe_allow_html=True)
        if rules is None or rules.empty:
            st.warning("No rules to plot.")
        else:
            fig, ax = plt.subplots()
            ax.scatter(rules["confidence"], rules["lift"])
            ax.set_xlabel("Confidence")
            ax.set_ylabel("Lift")
            st.pyplot(fig)

    st.write("")
    st.markdown("<div class='card'><h4>🕸️ Network Graph</h4></div>", unsafe_allow_html=True)

    g1, g2, g3 = st.columns(3)
    graph_edges = g1.slider("Edges (top rules)", 20, 150, 60, 10)
    graph_lift = g2.slider("Min lift (graph)", 1.0, 6.0, 2.0, 0.1)
    graph_conf = g3.slider("Min confidence (graph)", 0.05, 0.90, 0.30, 0.05)

    G = build_rule_graph(rules, top_edges=graph_edges, min_lift=graph_lift, min_conf=graph_conf)
    fig = draw_rule_graph(G, max_nodes=50)
    if fig is None:
        st.warning("No graph edges. Generate more rules or lower thresholds.")
    else:
        st.pyplot(fig)

elif page == "Rule Explorer":
    st.markdown("<div class='card'><h3>🔗 Rule Explorer</h3></div>", unsafe_allow_html=True)
    st.write("")

    if rules is None or rules.empty:
        st.warning("No rules found. Lower support/confidence in sidebar.")
    else:
        s1, s2, s3, s4 = st.columns([0.45, 0.18, 0.18, 0.19])
        query = s1.text_input("Search item (e.g., Banana, Strawberries)")
        lift_min = s2.slider("Min lift", 1.0, 6.0, 2.0, 0.1)
        conf_min = s3.slider("Min confidence", 0.0, 1.0, float(min_conf), 0.05)
        show_n = s4.slider("Rows", 20, 200, 100, 10)

        view = rules[["antecedents","consequents","support","confidence","lift","score"]].copy()
        view = view[(view["lift"] >= lift_min) & (view["confidence"] >= conf_min)]

        if query:
            q = query.lower()
            view = view[
                view["antecedents"].astype(str).str.lower().str.contains(q) |
                view["consequents"].astype(str).str.lower().str.contains(q)
            ]
        st.dataframe(make_displayable(view.head(show_n)), width="stretch")

elif page == "Recommender":
    st.markdown("<div class='card'><h3>🧠 Cart Recommender</h3><p style='opacity:0.85'>Popular demo carts + fallback recommendations.</p></div>", unsafe_allow_html=True)
    st.write("")

    all_items = sorted(list(basket_filtered.columns))

    popular = (
        data.groupby("product_name")["order_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(60)
        .index.tolist()
    )
    demo1 = popular[0:3]
    demo2 = popular[3:6]
    demo3 = popular[6:9]

    st.markdown("#### 🎯 One-click Demo Carts")
    colA, colB, colC = st.columns(3)

    if "cart" not in st.session_state:
        st.session_state["cart"] = [x for x in demo1 if x in all_items]

    if colA.button("Demo Cart 1"):
        st.session_state["cart"] = [x for x in demo1 if x in all_items]
    if colB.button("Demo Cart 2"):
        st.session_state["cart"] = [x for x in demo2 if x in all_items]
    if colC.button("Demo Cart 3"):
        st.session_state["cart"] = [x for x in demo3 if x in all_items]

    cart = st.multiselect("Select items in cart", all_items, default=st.session_state["cart"])
    st.session_state["cart"] = cart

    recs = recommend(cart, rules, data, top_n=12)
    if not recs:
        st.warning("No recommendations. Lower min_item_orders to 5 and min_support to 0.002.")
    else:
        st.dataframe(pd.DataFrame(recs), width="stretch")

elif page == "Bundles":
    st.markdown("<div class='card'><h3>📦 Bundle Generator</h3></div>", unsafe_allow_html=True)
    st.write("")
    b1, b2, b3 = st.columns(3)
    min_lift = b1.slider("Min lift", 1.0, 6.0, 2.0, 0.1)
    min_conf_b = b2.slider("Min confidence", 0.05, 0.80, 0.20, 0.05)
    topn = b3.slider("Top bundles", 5, 50, 20, 5)
    st.dataframe(build_bundles(rules, min_lift=min_lift, min_conf=min_conf_b, top_n=topn), width="stretch")

elif page == "Promo + Shelf":
    st.markdown("<div class='card'><h3>🎯 Promo Targeting + 📌 Shelf Insights</h3></div>", unsafe_allow_html=True)
    st.write("")
    tabA, tabB = st.tabs(["🎯 Promo Targets", "📌 Shelf Placement"])
    with tabA:
        hl, ls = st.columns(2)
        high_lift = hl.slider("High lift threshold", 1.0, 6.0, 2.0, 0.1)
        low_support = ls.slider("Max support (niche)", 0.001, 0.05, 0.02, 0.001)
        st.dataframe(promo_targets(rules, high_lift=high_lift, low_support=low_support, top_n=25), width="stretch")
    with tabB:
        ms = st.slider("Min support for shelf combos", 0.001, 0.10, 0.01, 0.001)
        st.dataframe(shelf_pairs(rules, min_support=ms, top_n=25), width="stretch")

elif page == "Category + Time":
    st.markdown("<div class='card'><h3>🧩 Category + ⏰ Time</h3></div>", unsafe_allow_html=True)
    st.write("")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        top_aisle, top_dept = category_popularity(data, top_n=15)
        st.markdown("**Top Aisles**")
        st.dataframe(top_aisle, width="stretch")
        st.markdown("**Top Departments**")
        st.dataframe(top_dept, width="stretch")
    with col2:
        tb = time_baskets(data)
        if tb is None or len(tb) == 0:
            st.warning("Time fields not available.")
        else:
            st.dataframe(tb, width="stretch")

elif page == "Export":
    st.markdown("<div class='card'><h3>⬇️ Export Results</h3></div>", unsafe_allow_html=True)
    st.write("")

    rules_export = rules.copy()
    if rules_export is not None and not rules_export.empty:
        rules_export["antecedents"] = rules_export["antecedents"].apply(set_to_str).astype(str)
        rules_export["consequents"] = rules_export["consequents"].apply(set_to_str).astype(str)

    fi_export = fi.copy() if fi is not None else pd.DataFrame(columns=["support","itemsets"])
    if not fi_export.empty:
        fi_export["itemsets"] = fi_export["itemsets"].apply(set_to_str).astype(str)

    bundles_export = build_bundles(rules, min_lift=2.0, min_conf=0.20, top_n=50)

    st.download_button("Download Rules (CSV)", rules_export.to_csv(index=False).encode("utf-8"), file_name="association_rules.csv")
    st.download_button("Download Frequent Itemsets (CSV)", fi_export.to_csv(index=False).encode("utf-8"), file_name="frequent_itemsets.csv")
    st.download_button("Download Bundles (CSV)", bundles_export.to_csv(index=False).encode("utf-8"), file_name="bundles.csv")