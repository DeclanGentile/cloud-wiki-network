import time, requests, pandas as pd, networkx as nx, matplotlib.pyplot as plt
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup

SEEDS = [
    # AWS
    "Amazon S3", "Amazon Redshift", "AWS Glue",
    # GCP
    "Google BigQuery", "Google Cloud Storage", "Google Cloud Dataflow",
    # Azure
    "Azure Synapse Analytics", "Azure Data Factory", "Azure Blob Storage",
    "Snowflake Inc.", "Databricks", "Apache Spark"
]
CRAWL_DEPTH = 1           
MAX_PAGES   = 280         
SLEEP_SECS  = 0.30        
VERBOSE     = True
OUT_PREFIX  = "cloud_services_wiki"
USER_AGENT  = "INST414-CloudWiki/1.0 (Declan Gentile; your_email@umd.edu; https://github.com/DeclanGentile)"

STRONG_TERMS = [
    # storage / warehouses
    "s3", "cloud storage", "gcs", "blob storage", "adls",
    "data warehouse", "warehouse", "redshift", "bigquery", "synapse",
    "snowflake", "spanner", "bigtable", "cosmos db",
    # etl/elt / processing
    "dataflow", "dataproc", "data factory", "glue", "databricks", "spark",
    "kafka", "pub/sub", "kinesis", "event hubs", "delta lake", "parquet",
    "object storage", "data lake", "lakehouse"
]

# We still allow the three platform pages explicitly (they’re useful entry points)
PLATFORM_TITLES = {
    "Amazon Web Services", "Google Cloud Platform", "Microsoft Azure"
}

# Block consumer/mobile/gaming/legal/media/etc that creep in
BLOCK_PATTERNS = [
    "prime", "video", "music", "kindle", "alexa", "echo", "ring (", "twitch",
    "imdb", "studios", "mgm", "freevee", "zappos", "whole foods",
    "cloud messaging", "firebase", "android", "c2dm", "gcm", "fcm",
    "song", "album", "film", "tv", "show", "lawsuit", " v. ",
    "football", "basketball", "hockey", "tennis", "video game", "biography", "band", "novel", "poem",
    "nextcloud"
]

def in_blocklist(title: str) -> bool:
    t = title.lower()
    return any(p in t for p in BLOCK_PATTERNS)

def is_skip_title(title: str) -> bool:
    t = title.lower()
    # skip disambiguation & Lists (noisy)
    return "(disambiguation)" in t or t.startswith("list of ")

def is_data_infra(title: str) -> bool:
    """Keep title if it’s clearly data infrastructure, or one of the 3 platform pages."""
    if title in PLATFORM_TITLES:
        return True
    t = title.lower()
    if in_blocklist(title):
        return False
    return any(term in t for term in STRONG_TERMS)

API = "https://en.wikipedia.org/w/api.php"
session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})
retries = Retry(total=5, backoff_factor=0.6,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=frozenset(["GET"]))
adapter = HTTPAdapter(max_retries=retries)
session.mount("https://", adapter); session.mount("http://", adapter)

def fetch_links_api(title: str) -> set:
    params = {
        "action":"query","prop":"links","titles":title,
        "plnamespace":0,"pllimit":"max","redirects":1,
        "format":"json","formatversion":"2"
    }
    links, batch = set(), 0
    while True:
        r = session.get(API, params=params, timeout=25); r.raise_for_status()
        data = r.json(); pages = data.get("query", {}).get("pages", [])
        before = len(links)
        for page in pages:
            for pl in page.get("links", []) or []:
                tgt = pl.get("title"); 
                if tgt: links.add(tgt)
        batch += 1
        if VERBOSE: print(f"      [API] {title}: batch {batch}, +{len(links)-before}", flush=True)
        cont = data.get("continue")
        if not cont: break
        params.update(cont); time.sleep(SLEEP_SECS)
    return links

def fetch_links_html(title: str) -> set:
    url = "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
    r = session.get(url, timeout=25); r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    links = set()
    for a in soup.select("#mw-content-text a[href^='/wiki/']"):
        href = a.get("href","")
        if ":" in href:  # skip Category:/File:/Help: etc
            continue
        tgt = href.split("/wiki/")[-1].replace("_"," ")
        if tgt: links.add(tgt)
    if VERBOSE: print(f"      [HTML] {title}: +{len(links)}", flush=True)
    return links

def fetch_links(title: str) -> set:
    try:
        return fetch_links_api(title)
    except requests.HTTPError as e:
        print(f"      [API blocked] {title}: {e}; fallback HTML", flush=True)
        return fetch_links_html(title)
    except Exception as e:
        print(f"      [API error] {title}: {e}; fallback HTML", flush=True)
        return fetch_links_html(title)

def crawl(seeds, depth=1, max_pages=300):
    visited, edges = set(), set()
    frontier = list(seeds)
    for d in range(depth + 1):
        if VERBOSE: print(f"[depth {d}] frontier size = {len(frontier)}", flush=True)
        next_frontier = []
        for i, src in enumerate(frontier, 1):
            if src in visited or len(visited) >= max_pages: 
                continue
            visited.add(src)
            if VERBOSE: print(f"  [{i}/{len(frontier)}] Fetching: {src}", flush=True)
            try:
                linked = fetch_links(src)
            except Exception as e:
                print(f"    [warn] fetch failed for {src}: {e}", flush=True)
                continue

            added = 0
            per_src_cap = 60  # limit children per source
            for dst in linked:
                if is_skip_title(dst) or not is_data_infra(dst):
                    continue
                edges.add((src, dst)); added += 1
                if d < depth and dst not in visited and added <= per_src_cap:
                    next_frontier.append(dst)

            if VERBOSE: print(f"    -> added {added} edges from {src}", flush=True)
            time.sleep(SLEEP_SECS)

        # global cap to keep layer small
        global_cap = 300
        if d < depth and len(next_frontier) > global_cap:
            if VERBOSE: print("    [cap] next_frontier limit reached", flush=True)
            next_frontier = next_frontier[:global_cap]

        frontier = next_frontier
        if len(visited) >= max_pages:
            break
    return visited, edges

def build_graph(edges):
    G = nx.DiGraph(); G.add_edges_from(edges)
    if G.number_of_nodes() == 0: return G
    largest = max(nx.weakly_connected_components(G), key=len)
    return G.subgraph(largest).copy()

def compute_metrics(G):
    if G.number_of_nodes() == 0:
        return pd.DataFrame(columns=["pagerank","in_degree","out_degree"])
    pr = nx.pagerank(G, alpha=0.85)
    indeg, outdeg = dict(G.in_degree()), dict(G.out_degree())
    df = pd.DataFrame({"title": list(G.nodes())}).set_index("title")
    df["pagerank"]   = df.index.map(pr).fillna(0)
    df["in_degree"]  = df.index.map(indeg).fillna(0).astype(int)
    df["out_degree"] = df.index.map(outdeg).fillna(0).astype(int)
    return df.sort_values("pagerank", ascending=False)

def plot_top_pagerank(df, k=15, out=f"{OUT_PREFIX}_top_pagerank.pdf"):
    top = df.head(k)
    plt.figure(figsize=(9,4))
    plt.barh(top.index[::-1], top["pagerank"].values[::-1])
    plt.title("Top pages by PageRank")
    plt.xlabel("PageRank")
    plt.tight_layout(); plt.savefig(out); plt.close()
    print("Saved:", out)

def plot_network_pretty(G, df, out="cloud_services_wiki_network.png", top_k_labels=12):
    H = G.to_undirected()
    pr = df["pagerank"].to_dict()
    n = H.number_of_nodes()

    # layout, kamada_kawai is tidy, spring with tuned k also works
    try:
        pos = nx.kamada_kawai_layout(H)
    except Exception:
        pos = nx.spring_layout(H, seed=42, k=0.7 / (n ** 0.5), iterations=200)

    # sizes from PageRank, mild sqrt to reduce extremes
    sizes = [6000 * (pr.get(v, 0) ** 0.5) + 60 for v in H.nodes()]

    plt.figure(figsize=(14, 9))
    nx.draw_networkx_edges(H, pos, alpha=0.12, width=0.7)
    nx.draw_networkx_nodes(H, pos, node_size=sizes)

    # label only the top-k nodes by PageRank
    top = list(df.head(top_k_labels).index)
    for node in top:
        x, y = pos[node]
        plt.text(
            x, y, node, fontsize=10, ha="center", va="center",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.0)
        )

    plt.margins(0.08)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print("Saved:", out)


def is_cloudy(title: str) -> bool:
    return (title in PLATFORM_TITLES) or is_data_infra(title)

def plot_top_pagerank_df(df, k=15, out=f"{OUT_PREFIX}_top_pagerank_CLOUDONLY.pdf"):
    top = df.head(k)
    plt.figure(figsize=(9,4))
    plt.barh(top.index[::-1], top["pagerank"].values[::-1])
    plt.title("Top pages by PageRank (Cloud/Data only)")
    plt.xlabel("PageRank")
    plt.tight_layout(); plt.savefig(out); plt.close()
    print("Saved:", out)

if __name__ == "__main__":
    print("Crawling… depth =", CRAWL_DEPTH, "max_pages =", MAX_PAGES, flush=True)
    try:
        visited, edges = crawl(SEEDS, depth=CRAWL_DEPTH, max_pages=MAX_PAGES)
    finally:
        # Always save partial edges if interrupted
        try:
            pd.DataFrame(list(edges or []), columns=["src","dst"]).to_csv(f"{OUT_PREFIX}_edges_partial.csv", index=False)
        except Exception:
            pass

    print(f"Collected nodes: {len(visited)} | edges: {len(edges)}", flush=True)

    # Save edge list
    pd.DataFrame(list(edges), columns=["src","dst"]).to_csv(f"{OUT_PREFIX}_edges.csv", index=False)
    print("Saved:", f"{OUT_PREFIX}_edges.csv", flush=True)

    # Build graph & metrics
    G = build_graph(edges)
    metrics = compute_metrics(G)
    metrics.to_csv(f"{OUT_PREFIX}_node_metrics.csv")
    print("Saved:", f"{OUT_PREFIX}_node_metrics.csv", flush=True)

    # Figures for full graph
    if G.number_of_nodes() > 0 and len(metrics) > 0:
        plot_top_pagerank(metrics, k=15, out=f"{OUT_PREFIX}_top_pagerank.pdf")
        plot_network_pretty(G, metrics, out=f"{OUT_PREFIX}_network.png")

    # Cloud/data-only view (no re-crawl)
    metrics_cloud = metrics[metrics.index.map(is_cloudy)].copy()
    metrics_cloud.to_csv(f"{OUT_PREFIX}_node_metrics_CLOUDONLY.csv")
    if len(metrics_cloud) > 0:
        plot_top_pagerank_df(metrics_cloud, k=15, out=f"{OUT_PREFIX}_top_pagerank_CLOUDONLY.pdf")

    # Console summaries
    print("\n=== Top 10 by PageRank (FULL GRAPH) ===")
    with pd.option_context("display.max_rows", 20, "display.width", 120):
        try:
            print(metrics.head(10)[["pagerank","in_degree","out_degree"]].round(6))
        except Exception:
            print(metrics.head(10))

    print("\n=== Top 10 by PageRank (CLOUD/DATA ONLY) ===")
    with pd.option_context("display.max_rows", 20, "display.width", 120):
        try:
            print(metrics_cloud.head(10)[["pagerank","in_degree","out_degree"]].round(6))
        except Exception:
            print(metrics_cloud.head(10))
