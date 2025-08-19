import numpy as np
import pandas as pd
import prince 
from itertools import combinations
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.spatial.distance import squareform
from pomegranate import *
from hmmlearn import hmm
from os.path import isfile, join, splitext
from os import listdir
from hyperopt import tpe, hp, fmin, hp, Trials
import matplotlib.pyplot as plt
from distinctipy import distinctipy
from solution_plotting import composeImage_2
import plotly.graph_objects as go
import random
import shutil
from PIL import Image
import networkx as nx 

def path_analyse_solution(cluster_labels, ids, file_name):
#     cluster_labels = test_subj_mem+1
#     ids = id_values

#     # Output file name
#     file_name = "clusters.txt"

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

def plot_different_components(subset_df, connected_components_df, threshold, solution_count, save_dir):   
    
    different_component_sankey = [subset_df.loc[list(connected_components_df.iloc[i]["Solution_clusters"])].sort_values("loss") for i in range(10)]
    all_comp_df = pd.concat([i.iloc[0] for i in  different_component_sankey],axis=1).T
    
    ## create a list of colors for the different sankey plots

    rep_values = np.repeat(max(all_comp_df.Sub_tot.values),len(all_comp_df))
    node_cols_dif_cmp = make_cols(len(all_comp_df))["sank"]
    node_cols_with_value = [(col[0], col[1], col[2], 0.8) for col in node_cols_dif_cmp]
    tiled_node_cols = np.repeat(node_cols_with_value, rep_values, axis=0)
    rgba_strings_list = [f'rgba({int(row[0])}, {int(row[1])}, {int(row[2])}, {row[3]})' for row in tiled_node_cols]
    sol_names = list(all_comp_df.index)
    name_fil = os.path.join(save_dir,f"Different_component_plot_thresh_{threshold}_subset_{solution_count}.png")
    sankey_for_labels(all_comp_df, sol_names, name_fil,"blue","SUBJ_Sankey","data", "extra",rgba_strings_list)

def different_threhold_plots(solution_df,number_of_solutions, threshold, distance_matrix_dir, save_dir):
    
    subset_df = solution_df.sort_values(by="loss")[0:number_of_solutions]
    
    best_index = subset_df.index
    dists = np.load(distance_matrix_dir)[best_index][:, best_index]

    sims = 1 - (dists + dists.T)
    sims[(sims < threshold) | (sims == 1)] = np.nan

    G = nx.to_networkx_graph(sims)
    G.remove_edges_from([(a, b) for a, b, attrs in G.edges(data=True) if np.isnan(attrs["weight"])])
    G.remove_nodes_from(list(nx.isolates(G)))
    mapping = {node: best_index[i] for i, node in enumerate(G.nodes)}
    H = nx.relabel.relabel_nodes(G, mapping)
    comps, lens = zip(*[(c, len(c)) for c in nx.connected_components(H)])
    connected_components_df = pd.DataFrame({'Solution_clusters': comps, 'Lens': lens}).sort_values(by='Lens', ascending=False)

    connected_components_df['Average loss'] = connected_components_df['Solution_clusters'].apply(lambda clusters: subset_df[subset_df.index.isin(clusters)]['loss'].mean())

    sets_components = list(connected_components_df["Solution_clusters"].values)
    node_cols = make_cols(len(sets_components)+1)["cdg"]
    node_cols_with_value = [(col[0], col[1], col[2], 0.9) for col in node_cols]
    rgba_strings_list = [f'rgba{row}' for row in node_cols_with_value]
    
    os.makedirs(save_dir , exist_ok=True)
    
    connected_components_df.to_csv(os.path.join(save_dir,"components_solutions_loss.csv"))
    
    plot_weighted_graph_components_colored(distance_matrix_dir, threshold, solution_df, number_of_solutions, 0.1, save_fig=True, save_dir = save_dir)
    
    for i, j in enumerate(connected_components_df['Solution_clusters']):
        comp_1_sols = subset_df[subset_df.index.isin(j)]
        sankey_for_labels(comp_1_sols, list(comp_1_sols.index), os.path.join(save_dir, f"Subject_Cluster_Component_{i}_Total_solutions_{len(j)}.png"),"blue","SUBJ_Sankey","data", "extra",rgba_strings_list[i])
        for k in range(len(comp_1_sols)):
            plot_sanks_and_rest(comp_1_sols.iloc[k],"data","extra",os.path.join(save_dir, f"Solutions_component_{k}"),ver=2)

def plot_graph_weight(G,color_map,thresh):
    elarge = [(u, v) for (u, v, d) in G.edges(data=True) if d["weight"] > thresh]
    esmall = [(u, v) for (u, v, d) in G.edges(data=True) if d["weight"] <= 0.03]

    pos = nx.spring_layout(G, k = 0.1,seed=7)  # positions for all nodes - seed for reproducibility

    fig,ax  = plt.subplots(figsize=(20,20))

    nx.draw_networkx_nodes(G, pos, node_size=700, ax=ax, node_color=color_map)

    nx.draw_networkx_edges(G, pos, edgelist=elarge, width=2, alpha=0.8, ax=ax)
    nx.draw_networkx_edges(
        G, pos, edgelist=esmall, width=6, alpha=0.006, edge_color="k", style="dashed", ax=ax)

    nx.draw_networkx_labels(G, pos, font_size=10, font_family="sans-serif", ax=ax)

    ax = plt.gca()
    ax.margins(0.08)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

def plot_weighted_graph_components_colored(dist_dir,threshold,sols,solution_count):
    
    best_index = np.array(list(sols.sort_values(by="loss")[0:solution_count].index))
    dists = np.load(dist_dir)[best_index][:, best_index]
    
    sims = 1 - (dists + dists.T)    
    sims[(sims < threshold) | (sims == 1)] = np.nan
    
    G_comp = nx.to_networkx_graph(sims)
    G_comp.remove_edges_from([(a, b) for a, b, attrs in G_comp.edges(data=True) if np.isnan(attrs["weight"])])
    G_comp.remove_nodes_from(list(nx.isolates(G_comp)))
    comps, lens = zip(*[(c, len(c)) for c in nx.connected_components(G_comp)])
    con_df = pd.DataFrame({'Solution_clusters': comps, 'Lens': lens}).sort_values(by='Lens', ascending=False)
    sets_components = list(con_df["Solution_clusters"].values)
    node_cols = make_cols(len(sets_components)+1)["cdg"]
    
    sims = 1 - (dists + dists.T)
    sims[(sims < threshold)]  = 0.01
    sims[sims == 1] = 0
        
    G = nx.to_networkx_graph(sims)
    G.remove_edges_from([(a, b) for a, b, attrs in G.edges(data=True) if np.isnan(attrs["weight"])])
    G.remove_nodes_from(list(nx.isolates(G)))

    color_map = []

    for node in G.nodes:
        color = node_cols[-1]
        for idx, node_set in enumerate(sets_components):
            if node in node_set:
                color = node_cols[idx]
                break
        color_map.append(color)
    
    ## Plot the graph 
    
    plot_graph_weight(G,color_map,threshold)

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
        if os.path.isfile(path) and "summary" not in filename:
            # shutil.move(path, sep_dir)
            os.remove(path)

def hmm_vis(sol_df,data,extra):
    
    hmm_states = int(sol_df["HMM_S"])
    data = preproc(sol_df["COND_REM"], data, extra)
    data_pre = data["data_v2"]
    cols = make_cols(sol_df["total_CDGs"] + 2)
    dis, _ = time_point_plot(data_pre, sol_df["labels"], cols["cdg"],path = False, version = 2)
    lab_dis = [i[:5] for i in dis]
    
    seq = sol_df["seqs"]
    
    np.random.seed(42)
    large_HMM = hmm.MultinomialHMM(n_components=hmm_states,n_iter=100,tol=0.01)
    large_HMM.fit([[j] for i in seq for j in i], [len(i) for i in seq])
    
    fig, axs = plt.subplots(nrows=3, ncols=1,figsize=(15,15))

    im0 = axs[0].imshow(large_HMM.emissionprob_)
    axs[0].set_title('Emmis')
    axs[0].set_yticks(range(large_HMM.emissionprob_.shape[0]))
    axs[0].set_xticks(range(large_HMM.emissionprob_.shape[1]))
    axs[0].set_xticklabels(lab_dis)
    axs[0].set_xlabel('CDGs')
    axs[0].set_ylabel('State')
    fig.colorbar(im0, ax=axs[0])

    im1 = axs[1].imshow(large_HMM.startprob_.reshape(1, hmm_states))
    axs[1].set_yticks([])
    axs[1].set_xticks(range(large_HMM.startprob_.reshape(1, hmm_states).shape[1]))
    axs[1].set_xlabel('States')
    axs[1].set_title('Start')
    fig.colorbar(im1, ax=axs[1])

    im2 = axs[2].imshow(large_HMM.transmat_)
    axs[2].set_yticks(range(large_HMM.transmat_.shape[0]))
    axs[2].set_xticks(range(large_HMM.transmat_.shape[1]))
    axs[2].set_xlabel('State')
    axs[2].set_ylabel('State')
    axs[2].set_title('Transitions')
    fig.colorbar(im2, ax=axs[2])

    plt.show()

def comb_img(im1,im2,save_dir,title):
    array1 = np.array(Image.open(im1))
    array2 = np.array(Image.open(im2))
    combined_image = np.zeros((array1.shape[0] + array2.shape[0], max(array1.shape[1], array2.shape[1]), 4), dtype=np.uint8)
    combined_image[:array1.shape[0], :array1.shape[1]] = array1
    combined_image[array1.shape[0]:, :array2.shape[1]] = array2
    combined_pil_image = Image.fromarray(combined_image)
    combined_pil_image.save(os.path.join(save_dir, f"COMP_{title}_CDG_Subj_Sankeys.png"))
    os.remove(im1)
    os.remove(im2)

def write_for_pathan(labels,ids_name,file_name,seq_len):
    
    from collections import Counter
    import numpy as np
    import pandas as pd

    labels = labels + 1
    ids = np.load("data/"+ids_name+".npy")[1::6]
    new = []
    
    for i in range(np.max(labels)+1):
        clust = ids[labels==i]
        new.append(clust)
    my_file = open(file_name+".txt", "w")
    my_file.write("k:" + str(len(new)))

    for j in range(len(new)):
        my_file.write("\n")
        my_file.write("cluster;"+ str(j+1) + ";node:")
        first = new[j]
        for i in range(len(first)):
            if i == len(new[j])-1:
                my_file.write( str(first[i])[:-2])
                print("Done")
            else:
                my_file.write( str(first[i])[:-2] + ",")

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

def load_sols_create_graph_opt(sol_dir, dist_dir, threshold):
    import networkx as nx
    import numpy as np
    ## Load solutions and distances  
    df_sols = load_solution_folder(sol_dir)
    dists = np.load(dist_dir)
    
    ## Convert distances to similaty and set threshold
    sims = 1 - (dists + dists.T)
    sims[(sims < threshold) | (sims == 1)] = np.nan
    
    # Create graph using the similarities
    G = nx.to_networkx_graph(sims)
    G.remove_edges_from([(a, b) for a, b, attrs in G.edges(data=True) if np.isnan(attrs["weight"])])
    G.remove_nodes_from(list(nx.isolates(G)))
    
    # Create dataframe from graph of all connected components:
    comps, lens = zip(*[(c, len(c)) for c in nx.connected_components(G)])
    connected_components_df = pd.DataFrame({'Solution_clusters': comps, 'Lens': lens}).sort_values(by='Lens', ascending=False)

    return G, df_sols, connected_components_df

def sankey_components_and_plots_opt_PLUS_PLOTS(data_dir, extra_dir, sol_dir, dist_dir, results_path, threshold):
    
    os.makedirs(results_path, exist_ok=True)
    graph, sols, comps = load_sols_create_graph_opt(sol_dir, dist_dir, threshold)
    t5 = sols.sort_values("loss")
    all_cl = [sols.loc[list(comps.iloc[i]["Solution_clusters"])].sort_values("loss") for i in range(5)]
    
    p = ["COND_REM","ALPHA","loss","MCA","HMM_S","total_CDGs","EPS_SUBJ","MIN_S_SUBJ","cond_int","subj_sil","subj_outl","Sub_tot"]
    
    data_all = [t5] + all_cl
    
    for col in p:
        fig, ax = plt.subplots(figsize=(15, 15))
        data = [com[col] for com in data_all]
        ax.violinplot(data, showmeans=True)
        ax.set_title(col)
        ax.set_xticks(range(1, len(data) + 1))
        ax.set_xticklabels([f"Sols:{len(comp)}" for comp in data])
        plt.savefig(os.path.join(results_path, f"violin_{col}.png"))
        plt.close(fig)
        
    sol_names = list(t5[0:5].index)
    
    top_5_cond = os.path.join(results_path,"SANKEY_TOP_5_COND.png")
    top_5_subj = os.path.join(results_path,"SANKEY_TOP_5_SUBJ.png")
    
    sankey_for_labels(t5[0:5], sol_names, top_5_cond,"red","CDG_Sankey",data_dir, extra_dir)
    sankey_for_labels(t5[0:5], sol_names, top_5_subj,"blue","SUBJ_Sankey",data_dir, extra_dir)
    
    comb_img(top_5_cond, top_5_subj, results_path, "TOP_5")



    comp_names = ["COMP_1","COMP_2","COMP_3","COMP_4","COMP_5"]
    all_comp_df = pd.concat([i.iloc[0] for i in  all_cl],axis=1).T

    all_comp_df_cond = os.path.join(results_path,"Five_Components_COND.png")
    all_comp_df_subj = os.path.join(results_path,"Five_Components_SUBJ.png")

    sankey_for_labels(all_comp_df, comp_names, all_comp_df_cond,"red","CDG","data", "extra")
    sankey_for_labels(all_comp_df, comp_names, all_comp_df_subj,"blue","SUBJ","data", "extra")

    comb_img(all_comp_df_cond, all_comp_df_subj, results_path, "Five_Components")


    for j in range(5):
        plot_sanks_and_rest(t5[0:5].iloc[j],data_dir,extra_dir,os.path.join(results_path,"TOP_5_summaries"),ver=2)
    
    for i in range(len(all_cl)):
        cond_im = os.path.join(results_path,f"SANKEY_COMP{i}_COND.png")
        subj_im = os.path.join(results_path,f"SANKEY_COMP{i}_SUBJ.png")
        
        sol_names = list(all_cl[i][0:5].index)
        
        sankey_for_labels(all_cl[i][0:5], sol_names, cond_im,"red","CDG_Sankey",data_dir, extra_dir)
        sankey_for_labels(all_cl[i][0:5], sol_names, subj_im,"blue","SUBJ_Sankey",data_dir, extra_dir)
        comb_img(cond_im, subj_im, results_path, i)
        
        for j in range(5):
            plot_sanks_and_rest(all_cl[i][0:5].iloc[j],data_dir,extra_dir,os.path.join(results_path,f"COMP_{i}_summaries"),ver=2)

def sankey_for_labels(solutions_to_sankey, names_sols, dir_name, col, title, dataset, dataset_extra, COLORS_FOR_SOLUTIONS):
    
    if col == "blue":
        label_list = solutions_to_sankey.subj_mem.values
    else:
        label_list = solutions_to_sankey.labels.values
    
    
    ## Sort arrays based on number of clusters: biggest first 
    unique_counts = np.array([len(np.unique(subarr)) for subarr in label_list])
    
    label_list = label_list[np.argsort(unique_counts)]
    names_sols = np.array(names_sols)[np.argsort(unique_counts)]
    
    
    size_of_list = len(label_list)
    unique_labels = np.unique(label_list[np.argmax([np.max(arr) for arr in label_list])])
    tr1, tr2, vals = [], [], []
    
    if np.any(np.equal(np.concatenate(label_list), -1)) and -1 not in unique_labels:
        unique_labels = np.insert(unique_labels, 0, -1)


    for i in range(size_of_list-1):
        trns = np.array([str(x) + ',' + str(y) for x, y in zip(label_list[i], label_list[i+1])])
        uniq, counts_1 = np.unique(trns, return_counts=True)
        vals += counts_1.tolist()
        tr1.extend([int(t.split(',')[0])+ len(unique_labels)* i for t in uniq])
        tr2.extend([int(t.split(',')[1]) + len(unique_labels)*(i+1) for t in uniq])

    ## If Subject Clusters with -1 outlier index:

    tran_labels = np.tile([f"Cluster{g}" for g in unique_labels], size_of_list)
    
    ## IF BLUE THAT MEANS SUBJECTS CLUSTERS:
    ## IF RED THATS CONDITIONS CLUSTERS AND THE NAMES AND COLORS CHANGE BASED ON THE COLORS IN THE SOLUTIONS PLOTS

    if col == "blue":
        tr1 = np.array(tr1) + 1
        tr2 = np.array(tr2) + 1
    else:
        dis_list = []
        col_list = []

        for index, row in solutions_to_sankey.iterrows():
            data = preproc(row["COND_REM"], dataset, dataset_extra)
            data_pre = data["data_v2"]
            cols = make_cols(row["total_CDGs"] + 2)
            dis, _ = time_point_plot(data_pre, row["labels"], cols["cdg"],path = False, version = 2)
            dis_list.append(dis[:-2])
            col_list.append(make_cols(row["total_CDGs"]+2)["sank"][:-2])
        
        concatenated_cols = np.concatenate([arr + [(0, 0, 0)] * (max(len(arr) for arr in col_list) - len(arr)) for arr in col_list])
        gta = [np.append(i,1) for i in concatenated_cols]
        cols_for_sankeys = [f"rgba{tuple(i)}" for i in gta]

        extended_arrays = [arr + ["TEST"] * (max(len(arr) for arr in dis_list) - len(arr)) for arr in dis_list]
        concatenated_array = np.concatenate(extended_arrays)
        
        tran_labels = concatenated_array
        col = cols_for_sankeys
        
    layout = go.Layout(
    autosize=False,
    width=1000,
    height=700)

    fig = go.Figure(data=[go.Sankey(
    node = dict(
      pad = 15,
      thickness = 20,
      line = dict(color = "black", width = 0.5),
      label = tran_labels,
      color = COLORS_FOR_SOLUTIONS),
    link = dict(
      source = tr1,
      target = tr2,
      value = vals))],layout=layout)

    fig.update_layout(title_text=title, font_size=10)
        
    for i in range(size_of_list):
        annotation_text = "SOLUTION: " + str(names_sols[i])
        fig.add_annotation(
            x = i / (size_of_list - 1),
            y= 1.05,  # y-coordinate of the annotation
            xref="paper",
            yref="paper",
            text=annotation_text,  # annotation text
            showarrow=False,  # hide arrow
            font=dict(size=12)  # font size of the annotation
        )
    
    fig.write_image(dir_name)

def preproc(cond_rem, t_dir, ext_dir):

    list_df = [pd.read_csv(join(t_dir, f), index_col=0).replace(0, np.NaN) for f in sorted(listdir(t_dir)) if isfile(join(t_dir, f))]
    ext_df = [pd.read_csv(join(ext_dir, f), index_col=0).replace(0, np.NaN).set_index(list_df[0].index) for f in sorted(listdir(ext_dir)) if isfile(join(ext_dir, f))]

    freq_df = list_df[0].apply(pd.value_counts, dropna=True).fillna(0)
    cols = list(set(list_df[0].columns) - set(freq_df.T.nsmallest(int(cond_rem),1).index.to_list()))
    dfs = [df.loc[:, cols] for df in list_df]

    ext_nam = [splitext(f)[0] for f in sorted(listdir(ext_dir)) if isfile(join(ext_dir, f))] 

    for i, ext in enumerate(ext_df):
        for j, df in enumerate(dfs):
            dfs[j] = pd.concat([df, ext.iloc[:, j].rename(ext_nam[i])], axis=1)

    for i in range(1, len(dfs)):
        dfs[i].fillna(dfs[i - 1], inplace=True)

    df_v1 = pd.concat(dfs, axis=0).sort_index(kind="mergesort").replace({1: "Diagnosed", np.NaN: "No"})

    ext_loc = df_v1[["Exit","Death"]] == "Diagnosed"
    df_v2 = df_v1[~ext_loc.any(axis=1)].drop(["Death","Exit"],axis=1)

    return {
        "data_v1":             df_v1.sort_index(axis=1),
        "data_v2":             df_v2.sort_index(axis=1),
        "ext_loc":             ext_loc.sort_index(axis=1),
        "seq_len":             len(list_df),
        "disease_list":        cols
    }


def time_point_clustering(df,alg,seq_len,metric,mca_dims=None,tot_CDG=None,eps_cond=None,min_s_cond=None,version=2,perform_MCA = True):

    # To run with UCR multivariate time series: 
    # perform_MCA = False
    # df = array of time series

    if perform_MCA == True:
        if version == 2:
            data_pre = df["data_v2"]
        elif version == 1:
            data_pre = df["data_v1"]

        mca = prince.MCA(n_components=int(mca_dims), engine="auto",random_state=42)
        mca_fit = mca.fit(data_pre)
        data = mca_fit.transform(data_pre).to_numpy()

    else:
        data = df

    has_outl = False

    if alg == "km":
        labels = KMeans(n_clusters=tot_CDG,init='k-means++',n_init="auto", random_state=42).fit_predict(data)
    elif alg == "db":
        labels = DBSCAN(eps=eps_cond, min_samples=min_s_cond).fit_predict(data)
    if metric == "sil":
        if alg == "db" and -1 in labels:
            has_outl = True
            if len(np.unique(labels)) < 3 or len(labels[labels == -1]) >= (len(labels)//3):
                int_meas = 0    
            else:
                int_meas = silhouette_score(data[labels!=-1], labels[labels!=-1])
        else:
            int_meas = silhouette_score(data, labels)
    elif metric == "dav":
        int_meas = davies_bouldin_score(data, labels)

    if has_outl:
        labels = labels + 1

    if version == 2:
        ext_loc = df["ext_loc"]
        lab_ext = np.zeros(len(ext_loc),dtype=int)
        lab_ext[~ext_loc.any(axis=1)] = labels
        lab_ext[ext_loc["Death"]] = np.max(labels) + 1
        lab_ext[ext_loc["Exit"]] = np.max(labels) + 2

        seq = lab_ext.reshape([-1, seq_len])
    else:
        seq = labels.reshape([-1, seq_len])
        lab_ext = "None"
    
    cluster_arr, clust_arr_counts = np.unique(labels, return_counts=True)
    
    return {"cond_int":int_meas,
            "outlier_cdg": has_outl,
            "seqs":seq,
            "labels":labels,
            "full_ext_labels": lab_ext,
            "uniq_cdg":cluster_arr,
            "uniq_cdg_count":clust_arr_counts,
            "total_CDGs":len(cluster_arr)}

def subject_clustering(seq,hid_s,eps,mins):

    dist = HMM_dists(seq, hid_s)

    if dist is not None:
        labels = DBSCAN(eps=eps,min_samples=mins,metric='precomputed').fit_predict(dist)
        clust_arr, clus_counts = np.unique(labels, return_counts=True)

        if len(clust_arr) <= 2:
                int_meas = 0
                outl_count = len(dist)
        else:
            mask = labels != -1
            mask_2d = np.outer(mask, mask)  
            filt_dist = dist[mask_2d].reshape(sum(mask), -1)
            no_outl = labels[mask]
            int_meas = silhouette_score(filt_dist, no_outl,metric='precomputed')

            outl_count = list(labels).count(-1)
            if outl_count > (len(dist)//3):
                int_meas = 0
    else:
        labels = clust_arr = clus_counts = [0]
        outl_count = int_meas = 0

    return {"subj_sil":int_meas,
            "subj_mem":labels,
            "subj_clus":clust_arr,
            "subj_clus_prop":clus_counts,
            "subj_outl":outl_count}

def HMM_dists(seq,states):
    np.seterr(divide='ignore', invalid='ignore') ## Set division by zero does not cause error
    
    np.random.seed(42)

    large_HMM = hmm.MultinomialHMM(n_components=states,n_iter=100,tol=0.01)
    large_HMM.fit([[j] for i in seq for j in i], [len(i) for i in seq])
    emiss = [DiscreteDistribution(dict(enumerate(large_HMM.emissionprob_[emis_mat,:]))) for emis_mat in range(states)]
    model = HiddenMarkovModel.from_matrix(large_HMM.transmat_, emiss, large_HMM.startprob_)
    model.bake()

    tr_mat = np.array(list(map(lambda x: model.forward_backward(x)[0][:states,:states], seq)))
    norm = tr_mat / tr_mat.sum(axis=-1, keepdims=True)

    combs = np.array(list(combinations(norm, 2)))
    dist_list = squareform(np.maximum(-np.log(np.true_divide(np.sum(np.sqrt(np.multiply(combs[:,0,:,:],combs[:,1,:,:])), axis=(1,2)), states)),0))

    return dist_list if np.all(np.isfinite(dist_list)) else None

def pipeline(preproc, par, cond_alg, int_meas, version, perform_MCA = True):

    cond_results = time_point_clustering(preproc, cond_alg, preproc["seq_len"],
                                        int_meas, mca_dims = par.get("MCA"), tot_CDG=par.get("KM"),
                                        eps_cond=par.get("EPS_COND"), min_s_cond=par.get("MIN_S_COND"),
                                        version=version, perform_MCA = perform_MCA)
    
    subj_results = subject_clustering(cond_results["seqs"], par["HMM_S"], par["EPS_SUBJ"], par["MIN_S_SUBJ"])

    return {**cond_results, **subj_results}

def pipeline_UCR(preproc, par, cond_alg, int_meas, version, sequence_length, perform_MCA = True):

    cond_results = time_point_clustering(preproc, cond_alg, sequence_length,
                                        int_meas, mca_dims = par.get("MCA"), tot_CDG=par.get("KM"),
                                        eps_cond=par.get("EPS_COND"), min_s_cond=par.get("MIN_S_COND"),
                                        version=version, perform_MCA = perform_MCA)
    
    subj_results = subject_clustering(cond_results["seqs"], par["HMM_S"], par["EPS_SUBJ"], par["MIN_S_SUBJ"])

    return {**cond_results, **subj_results}


def hyperopt_pipeline(data, extra, alpha, cond_rem, alg, int_meas, version, evals, results_directory):

    time_data = preproc(cond_rem, data, extra)

    params = {"MCA": hp.uniformint("MCA", 5, len(time_data["disease_list"]) - cond_rem),
            "HMM_S": hp.uniformint("HMM_S", 2, 7),
            "EPS_SUBJ": hp.uniform("EPS_SUBJ", 0, 0.5),
            "MIN_S_SUBJ": hp.uniformint("MIN_S_SUBJ", 2, 200)}
    
    if alg == "km": space = {**params, "KM": hp.uniformint("KM", 5, 15)}

    elif alg == "db": space = { **params,"EPS_COND": hp.uniform("EPS_COND", 0, 0.5),
                                "MIN_S_COND": hp.uniformint("MIN_S_COND", 2, 200)}

    res_list = []

    def objective_func(par):
        
        tot_res = pipeline(time_data, par, alg, int_meas, version)
        res_list.append(tot_res)
        if len(tot_res["subj_clus"]) <= 3:
            loss_val = 0
        else:
            loss_val = -((1-alpha) * tot_res["subj_sil"] + alpha * tot_res["cond_int"])

        return loss_val

    trials = Trials()

    best = fmin(
        fn=objective_func,
        space=space,      
        algo=tpe.suggest, 
        max_evals=evals,
        trials=trials
    )
    print(best)

    trail_df = pd.DataFrame({'loss': [r['loss'] for r in trials.results],
                             'id': list(range(evals)),
                             **trials.vals})

    res_df = pd.DataFrame(res_list,index=pd.RangeIndex(evals).astype(object))
    res_df["id"] = [trial["tid"] for trial in trials.trials]
    merged_df = trail_df.merge(res_df, on="id")

    merged_df["COND_REM"] = cond_rem
    merged_df["ALPHA"] = alpha

    name_fil = f"CON_R_{cond_rem}_ALPH_{alpha}_COND_ALG_{alg}_INT_MEAS_{int_meas}.pkl"
    
    results_path = results_directory
    # results_path = os.path.join("/data/acp20bv", results_directory)
    os.makedirs(results_path, exist_ok=True)

    merged_df.to_pickle(os.path.join(results_path, name_fil))

def make_cols(n):
    colors = distinctipy.get_colors(int(n), [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (0, 0, 0),(1, 1, 0)], rng=54)
    return {"cdg": colors[::-1], "sank": [distinctipy.get_rgb256(i) for i in colors][::-1]} 


def time_point_plot(data, mem, cols, fig_size = (15, 20), path = False, version=2,outliers=False):
    figs = []
    names = []

    df = data.apply(pd.value_counts).T
    for i in np.unique(mem):
        df[f"CDG_{i}"] = data[mem==i].apply(pd.value_counts).T.Diagnosed.fillna(0)
        df[f"Counts_{i}"] = data[mem==i].apply(pd.value_counts).T.Diagnosed.fillna(0)

        df[f"Scores_{i}"] = df[f"Counts_{i}"] * len(mem) / df.Diagnosed / sum(mem == i)

        df.loc[df.Diagnosed == 0, f"Scores_{i}"] = 0
        df.loc[df.No == 0, f"Scores_{i}"] = 10

        df[f"Scores_{i}"].fillna(0)
        df[f"Normalised_scores_{i}"] = df[f"Scores_{i}"] / np.linalg.norm(df[f"Scores_{i}"])
        df = df.sort_values(by=f"Normalised_scores_{i}", ascending=True)
        
        cdg_name = df[f"Normalised_scores_{i}"].idxmax()

        ## Changing the names from the Condition names to the CDG 1 names:

        names.append(f"EG {i}")

        # names.append(cdg_name)

        fig, axes = plt.subplots(nrows=1, ncols=2)

        df[f"Count_total{i}"] = df["Diagnosed"] - df[f"Counts_{i}"]
        df[[f"CDG_{i}", f"Count_total{i}"]].plot(kind = "barh",stacked=True, width = 0.5, figsize=fig_size, color=['red','lightgray'] , ax=axes[0], legend=None).invert_xaxis()
        axes[0].set_title(f'Counts:{sum(mem == i)}' , fontsize=30)
        axes[0].tick_params(axis='y', labelsize=30)
        axes[0].set_xlabel('Counts', fontsize=30)

        ax0 = axes[0].twinx()
        ax0.set_ylim(axes[0].get_ylim())
        ax0.tick_params(axis='y', labelsize=30)
        custom_ticks_just_nums = ["{}/{}".format(b, c) for b, c in zip(df[f"CDG_{i}"].astype(int), df["Diagnosed"].astype(int))]
        ax0.set_yticks(axes[0].get_yticks())
        ax0.set_yticklabels(custom_ticks_just_nums)

        df[f"Normalised_scores_{i}"].plot(kind = "barh",stacked=True,figsize=fig_size, color=cols[i], ax=axes[1],legend=None)
        
        axes[1].set_title(f"EG {i}: {cdg_name}", fontsize=30)
        axes[1].set_xlabel('EGS', fontsize=30)
        axes[1].set_yticks([])

        axes[1].grid(False)
        axes[0].grid(False)
        plt.tight_layout()
        figs.append(fig)
        plt.close()
        
        if path:
            os.makedirs(path, exist_ok=True)
            fig.savefig(os.path.join(path, f"_CDG_{i}.png"), facecolor='white', transparent=False)
    
    names += ["Death", "Exit"] if version == 2 else []

    return names, figs



def time_point_plot_OLD(data, mem, cols, fig_size = (10, 16), path = False, version=2,outliers=False):

    figs = []
    names = []
    for i in np.unique(mem):        
        df = data.apply(pd.value_counts).T
        df["counts"] = data[mem==i].apply(pd.value_counts).T.Diagnosed
        df['scores'] = df.counts * len(mem) / df.Diagnosed / sum(mem == i)
        df.loc[df.Diagnosed == 0, "scores"] = 0
        df.loc[df.No == 0, "scores"] = 10
        df['scores'] = df['scores'].fillna(0)
        df.scores = df.scores / np.linalg.norm(df.scores)
        df = df.sort_values(by="scores", ascending=True)
        names.append(df.scores.idxmax())

        fig, axes = plt.subplots(nrows=1, ncols=1)
        df.scores.plot.barh(figsize=fig_size,color=cols[i],subplots=False,ax=axes)

        if i == 0 and outliers == True:
            axes.set_title("Outlier_CDG", fontsize=30)
            axes.tick_params(axis='y', labelsize=30)
            names.append("Outlier_CDG")
        else:
            axes.set_title(f"Disease Group {i+1}: {df.scores.idxmax()}", fontsize=30)
            axes.tick_params(axis='y', labelsize=30)
            axes.set_xlabel('Event Group Score', fontsize=30)
        figs.append(fig)
        plt.tight_layout()
        plt.close()
        
        if path:
            os.makedirs(path, exist_ok=True)
            fig.savefig(os.path.join(path, f"_CDG_{i}.png"), facecolor='white', transparent=False)

    
    names += ["Death", "Exit"] if version == 2 else []

    return names, figs

def sequence_sankey(seqs, s_mem, dis, cols, clus = None, path = None, size = (2000, 700), f_size = 30):

    seqs = seqs[s_mem == clus] if clus is not None else seqs
    T = seqs.shape[1]

    n = len(dis)
    til1, til2 = [np.tile([f"rgba{tuple(i + (a,))}" for i in cols], T) for a in (0.8, 0.4)]
    tr1, tr2, vals, links = [], [], [], [] # Initial Stage, Final Stage, Counts of transitions, Colors of the specific transitions 
 
    for i in range(T-1):
        trns = np.array([str(x) + ',' + str(y) for x, y in zip(seqs[:, i], seqs[:, i+1])])
        uniq, counts = np.unique(trns, return_counts=True)
        vals += counts.tolist()

        tr1.extend([int(t.split(',')[0]) + n*i for t in uniq])
        tr2.extend([int(t.split(',')[1]) + n*(i+1) for t in uniq])
        links.extend(til2[[int(t.split(',')[0]) + n*(i+1) for t in uniq]])

    fig = go.Figure(data=[go.Sankey(
                    node = dict(pad = 15, thickness = 20,
                                line = dict(color = "black", width = 0.5),
                                label = np.tile(dis,T),
                                color = np.tile(til1,T)),
                    link = dict(source = tr1, target = tr2, value = vals, color = links))])
    
    if clus == -1:
        fig.update_layout(title_text=f"Outliers: {clus} Size: {len(seqs)}" if clus is not None else f"All Sequences: {len(seqs)}", font_size= f_size, width=size[0] , height=size[1])
    else:
        fig.update_layout(title_text=f"Sequence Cluster {clus} Size: {len(seqs)}" if clus is not None else f"All Sequences: {len(seqs)}", font_size= f_size, width=size[0] , height=size[1])
    
    if path is not None:
        fig.write_html(os.path.join(path, f"Subject_Cluster_{str(clus)}.html" if clus is not None else "All_subjects.html"))
        fig.write_image(os.path.join(path, f"Subject_Cluster_{str(clus)}.png" if clus is not None else "All_subjects.png"))





