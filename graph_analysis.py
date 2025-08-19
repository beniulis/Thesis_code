import numpy as np
from clustering_pipeline import *
from solution_plotting import *
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
import matplotlib.ticker as ticker
import IPython.display
import plotly.express as px
import ipywidgets as widgets
from IPython.display import display, clear_output, HTML
from pathlib import Path
from tqdm.notebook import trange, tqdm
import time
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from collections import Counter
import seaborn as sns

def load_solution_folder(sol_dir):
    import re
    import pandas as pd
    # Get a list of all files in the solution folder
    sol_files = [f for f in os.listdir(sol_dir) if os.path.isfile(os.path.join(sol_dir, f))]

    # Read in each file as a DataFrame and add a new column for the index
    dfs = [pd.DataFrame([pd.read_pickle(os.path.join(sol_dir, f))]).assign(index_new=int(re.search(r'\d+', f).group())) for f in sol_files]

    # Concatenate all DataFrames into one and set the index to the new column
    df = pd.concat(dfs, axis=0, ignore_index=True).astype({'index_new': int}).set_index('index_new', drop=True)
    df['Sub_tot'] = df.apply(lambda x: len(x['subj_clus']), axis=1)

    return df

def create_graph(sims_matrix,sub_id):
    G = nx.to_networkx_graph(sims_matrix)
    mapping = {node: sub_id[i] for i, node in enumerate(G.nodes)}
    G = nx.relabel.relabel_nodes(G, mapping)
    G.remove_edges_from([(a, b) for a, b, attrs in G.edges(data=True) if np.isnan(attrs["weight"])])
    G.remove_nodes_from(list(nx.isolates(G)))
    return G

def path_analyse_solution(cluster_labels, ids, file_name):

    if -1 in cluster_labels:
        cluster_labels = cluster_labels+2
    if 0 in cluster_labels:
        cluster_labels = cluster_labels+1

    # Determine the number of clusters
    num_clusters = len(set(cluster_labels))

    # Create a dictionary to store clusters
    clusters = {i: [] for i in range(1, num_clusters + 1)}

    # Group IDs by clusters
    for i, label in enumerate(cluster_labels):
        clusters[label].append(ids[i])

    # Write clusters to a text file
    with open(file_name, "w") as file:
        file.write("db:dbSNACK\n")
        file.write(f"k:{num_clusters}\n")
        for cluster_num, cluster_ids in clusters.items():
            cluster_line = f"cluster;{cluster_num};node:{','.join(map(str, cluster_ids))}\n"
            file.write(cluster_line)

## WHEN NO GRAPH IS USED THIS FUNCTION PLOTS SOLUTIONS AND SHOWS THE PARAMETERS:

def plot_solutions_no_graph(sols, solution_count, data, extra, CDG_threshold = False, outlier_total = False, HMM_states_selection = False, subj_cluster_selection = False):

    save_dir = Path(f"{data}_subset_{solution_count}")

    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(2, 2, figsize=(8, 8))
    ax[0, 0].hist(sols.KM, bins=20)
    ax[0, 0].set_xlabel('CDG Value Range')
    ax[0, 0].set_ylabel('Frequency')
    ax[0, 1].hist(sols.subj_outl, bins=20)
    ax[0, 1].set_xlabel('Outlier Range')
    ax[0, 1].set_ylabel('Frequency')
    ax[1, 0].hist(sols.HMM_S, bins=20)
    ax[1, 0].set_xlabel('HMM Range')
    ax[1, 0].set_ylabel('Frequency')
    ax[1, 1].hist(sols.Sub_tot, bins=20)
    ax[1, 1].set_xlabel('Subject Range')
    ax[1, 1].set_ylabel('Frequency')
    fig.tight_layout()

    ## IF THE PARAMETERS ARE SELECTED TO BE IN A SPECIFIC RANGE
    
    if CDG_threshold:
        CDG_lower, CDG_upper = CDG_threshold
        ax[0, 0].axvspan(CDG_lower, CDG_upper, alpha=0.1, color='red')
        sols = sols[(sols['KM'] >= CDG_lower) & (sols['KM'] <= CDG_upper)]
        print("Solutions after CDG filtering: ",len(sols))
    if outlier_total:
        outlier_lower, outlier_upper = outlier_total
        ax[0, 1].axvspan(outlier_lower, outlier_upper, alpha=0.1, color='red')
        sols = sols[(sols['subj_outl'] >= outlier_lower) & (sols['subj_outl'] <= outlier_upper)]
        print("Solutions after outlier filtering: ",len(sols))
    if HMM_states_selection:
        HMM_lower, HMM_upper = HMM_states_selection
        ax[1, 0].axvspan(HMM_lower, HMM_upper, alpha=0.1, color='red')
        sols = sols[(sols['HMM_S'] >= HMM_lower) & (sols['HMM_S'] <= HMM_upper)]
        print("Solutions after HMM filtering: ",len(sols))
    if subj_cluster_selection:
        subj_lower, subj_upper = subj_cluster_selection
        ax[1, 1].axvspan(subj_lower, subj_upper, alpha=0.1, color='red')
        sols = sols[(sols['Sub_tot'] >= subj_lower) & (sols['Sub_tot'] <= subj_upper)]
        print("Solutions after subject filtering: ",len(sols))

    plt.savefig(save_dir / "parameters_of_solutions.png")
    plt.close()

    # THIS PLOTS ALL THE SOLUTIONS

    sols = sols.sort_values(by="loss")[0:solution_count]

    for i in range(len(sols)):
        plot_sanks_and_rest(sols.iloc[i],  data, extra, save_dir, ver=2)

    # THIS PLOTS THE SANKEYS OF ALL THE SOLUTIONS

    sankey_for_labels(sols, list(sols.index), save_dir / f"{len(sols)}_Sol_Subj_Sankeys.png", "blue", "Different Components", data, extra, "blue")
    sankey_for_labels(sols, list(sols.index), save_dir / f"{len(sols)}_Sol_CDG_Sankeys.png", "red", "Different Components", data, extra, "red")

def plot_different_components(subset_df, comp_df, save_dir, data, extra, unconncted_sols):

    comp_df = comp_df.sort_values(by='Lens', ascending=False).reset_index(drop=True)

    comp_df['Component_Name'] = comp_df.index

    ## The function takes a dataframe of solutions and the connected component dataframe
    ## and plots the sankeys of the solutions, selecting a single solution from each component with the lowest loss

    all_df = pd.concat([i.iloc[0] for i in [subset_df.loc[list(comp_df.iloc[i]["Solution_clusters"])].sort_values("loss") for i in range(len(comp_df))]],axis=1).T
    all_df = pd.concat([all_df,unconncted_sols],axis=0)

    print(all_df)

    all_df['Component_Name'] = all_df.index.map(lambda x: comp_df[comp_df['Solution_clusters'].map(lambda y: x in y)]['Component_Name'].values[0] if x not in list(unconncted_sols.index) else -1)
    all_df.sort_values(by="Component_Name",inplace=True)

    col_val = [(col[0], col[1], col[2], 0.9) for col in make_cols(len(all_df.Component_Name.unique()))["sank"]]

    os.makedirs(save_dir, exist_ok=True)

    sank_col_arr = []

    # go through the all_df dataframe and if the component name is an integer append the color value of the same index if the component name is -1 append the last color value in the list

    for i in range(len(all_df)):
        if all_df.iloc[i]["Component_Name"] == -1:
            sank_col_arr.append(col_val[-1])
        else:
            sank_col_arr.append(col_val[all_df.iloc[i]["Component_Name"]])

    sorted_indices = np.argsort(np.array([len(np.unique(subarr)) for subarr in all_df.subj_mem.values]))

    sank_col_arr = [sank_col_arr[i] for i in sorted_indices]
    tile_col = np.repeat(sank_col_arr, [max([len(list(arr)) for arr in all_df.subj_clus_prop.values]) for i in all_df.subj_clus_prop.values], axis=0)
    rgb_list = [f'rgba({int(row[0])}, {int(row[1])}, {int(row[2])}, {row[3]})' for row in tile_col]
    
    # Subject and CDG sankeys

    sankey_for_labels(all_df, list(all_df.index), Path(save_dir) / f"Different_component_{len(all_df)}_Subjects.png", "blue", "Different Components", data, extra, rgb_list)
    sankey_for_labels(all_df, list(all_df.index), Path(save_dir) / f"Different_component_{len(all_df)}_CDGs.png", "red", "Different Components", data, extra, "red")

def sankey_for_labels(solutions_to_sankey, names_sols, dir_name, col, title, dataset, dataset_extra, sankey_col):

    ## COMMMON ERROR WITH LABELS NOT APPEARING PROPERLY DUE TO THE tr1 + 1 and tr2 + 1, REMOVE THE +1 TO FIX ISSUE

    ## IF BLUE THAT MEANS SUBJECTS CLUSTERS:
    ## IF RED THATS CONDITIONS CLUSTERS AND THE NAMES AND COLORS CHANGE BASED ON THE COLORS IN THE SOLUTIONS PLOTS
    
    import plotly.io as pio
    
    if col == "blue":
        label_list = solutions_to_sankey.subj_mem.values
    else:
        label_list = solutions_to_sankey.labels.values
    
    # Sort arrays based on the number of clusters: biggest first
    sorted_indices = np.argsort([len(np.unique(subarr)) for subarr in label_list])

    label_list, names_sols = np.array(label_list)[sorted_indices], np.array(names_sols)[sorted_indices]

    # Find unique labels considering outliers
    unique_labels = np.unique(label_list[np.argmax([np.max(arr) for arr in label_list])])
    unique_labels = np.insert(unique_labels, 0, -1) if -1 in np.concatenate(label_list) and -1 not in unique_labels else unique_labels

    tr1, tr2, vals = [], [], []

    for i in range(len(label_list)-1):
        trns, counts = np.unique([f"{x},{y}" for x, y in zip(label_list[i], label_list[i+1])], return_counts=True)
        vals.extend(counts)
        tr1.extend([int(t.split(',')[0]) + len(unique_labels) * i for t in trns])
        tr2.extend([int(t.split(',')[1]) + len(unique_labels) * (i+1) for t in trns])

    tran_labels = np.tile([f"Cluster{g}" for g in unique_labels], len(label_list))
    
    if col == "blue":
        tr1 = np.array(tr1) + 1
        tr2 = np.array(tr2) + 1
    else:
        solutions_to_sankey = solutions_to_sankey.sort_values(by="KM",ascending=True)
        dis_list, col_list = [], []

        for _, row in solutions_to_sankey.iterrows():
            cols = make_cols(row["total_CDGs"] + 2)
            col_list.append(cols["sank"][:-2])
            dis, _ = time_point_plot(preproc(row["COND_REM"], dataset, dataset_extra)["data_v2"], row["labels"], cols["cdg"])
            dis_list.append(dis[:-2])
        
        tran_labels = np.concatenate([arr + ["TEST"] * (max(len(arr) for arr in dis_list) - len(arr)) for arr in dis_list])

        # COLORS FOR THE SANKEY PLOT
        col_matrix = np.concatenate([arr + [(0, 0, 0)] * (max(len(arr) for arr in col_list) - len(arr)) for arr in col_list])
        sankey_col = [f"rgba{tuple(i)}" for i in [np.append(i, 1) for i in col_matrix]]

    fig = go.Figure(
        data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=tran_labels,
                color=sankey_col),
            link=dict(
                source=tr1,
                target=tr2,
                value=vals))],
        layout=go.Layout(
            autosize=True,
            width=1200 + 350*len(label_list),
            height=900 + 50*len(label_list))
    )

    fig.update_layout(title_text=title, font_size=30)

    x_pos = (len(label_list) - 1)

    if x_pos == 0:
        x_pos = 1

    for i, name_sol in enumerate(names_sols):
        annotation_text = "Sol: " + str(name_sol)
        fig.add_annotation(
            x=i / x_pos,
            y=1.05,  # y-coordinate of the annotation
            xref="paper",
            yref="paper",
            text=annotation_text,  # annotation text
            showarrow=False,  # hide arrow
            font=dict(size=30)  # font size of the annotation
        )
    
    pio.write_image(fig, dir_name)    
    fig.write_html(str(dir_name)[:-3]+"html")


def plot_sanks_and_rest(sol_df,data_dir,ext_dir,save_dir,ver=2):

    from pathlib import Path
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

    data = preproc(sol_df["COND_REM"], data_dir, ext_dir)

    if ver == 2:
        data_pre = data["data_v2"]
        cols = make_cols(sol_df["total_CDGs"] + 2)
    else:
        data_pre = data["data_v1"]
        cols = make_cols(sol_df["total_CDGs"])

    dis, _ = time_point_plot(data_pre, sol_df["labels"], cols["cdg"], path = save_dir, version = ver)
    
    if data_dir == "data":
        id_values = np.array(pd.read_csv('snack_v1.csv',encoding='latin-1').lopnr.values).astype(int)
    else:
        id_values = np.array(pd.read_csv('care75_luis.csv')["ID"].values).astype(int)

    path_analyse_solution(sol_df["subj_mem"], id_values, os.path.join(save_dir, "sequenC_solution_" + str(sol_df.name) + "_summary.txt"))

    directory1 = Path(save_dir)
    sep_dir = directory1 / str(sol_df.name)
    os.makedirs(sep_dir , exist_ok=True)
    
    for i in np.append(np.unique(sol_df["subj_mem"]),None):
        
        sequence_sankey(sol_df["seqs"], sol_df["subj_mem"], dis, cols["sank"], clus=i, path=save_dir)

    solSumm = os.path.abspath(os.path.join(save_dir, str(sol_df.name) + "_summary" +'.' + "png"))
    headerTMP = os.path.abspath(os.path.join(save_dir, 'tmp.' + "png"))
    composeImage_2(solSumm, headerTMP, save_dir, sol_df.to_frame().T)

    os.makedirs(sep_dir , exist_ok=True)

    for filename in os.listdir(save_dir):
        path = os.path.join(save_dir, filename)
        if os.path.isfile(path) and "html" in filename:
            shutil.move(path, sep_dir)
        if os.path.isfile(path) and "summary" not in filename:
            # shutil.move(path, sep_dir)
            os.remove(path)

