import numpy as np
import os
from os import listdir
from os.path import isfile, join
import pandas as pd
from hmm_clust_functions import process_data, condition_clus_2
import matplotlib.pyplot as plt
from distinctipy import distinctipy
import os, sys
import pandas as pd
import dataframe_image as dfi
import fnmatch
from PIL import Image
from math import floor, ceil, sqrt
import networkx as nx
Image.MAX_IMAGE_PIXELS = None

def extract_summ(source_dir,dest_dir):
    import os
    import shutil
    os.makedirs(dest_dir, exist_ok=True)
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file.endswith('.png'):
                # Construct the path to the png file in the current folder
                file_path = os.path.join(root, file)
                
                parent_dir_name = os.path.basename(os.path.normpath(root))
                new_file_name = f"{parent_dir_name}.png"
                new_file_path = os.path.join(dest_dir, new_file_name)
                # Copy the png file to the destination directory
                shutil.copy(file_path, new_file_path)
    shutil.rmtree(source_dir)

def plot_unique_sols(data, extra, sols,comps,dists,dest_dir,version):
    
    df_comps = pd.concat([sols.loc[list(row["Solution_clusters"])] ["LOSS_VAL"].nsmallest(10) for _, row in comps.iloc[:5].iterrows()], axis=1).index
    df_sil_ind = sols.sort_values(by="LOSS_VAL")[0:10].index
    all_inds = np.unique(np.array(list(df_comps) + list(df_sil_ind)))
    
    dists = np.load(os.path.join("distances_from_all",dists))
    num_sols = np.arange(len(dists))
    sims = 1 - (dists + dists.T)
    dist_df = pd.DataFrame(sims, index=num_sols, columns=num_sols)

    sub = dist_df.loc[all_inds,all_inds]
    fd = sub[sub > 0.8]
    lab = dict(zip(np.arange(len(dists)), all_inds))
    
    G = nx.to_networkx_graph(fd.to_numpy())
    nx.relabel_nodes(G, lab, copy=False)
    G.remove_edges_from([(a, b) for a, b, attrs in G.edges(data=True) if np.isnan(attrs["weight"])])
    G.remove_nodes_from(list(nx.isolates(G)))
    comps, lens = zip(*[(c, len(c)) for c in nx.connected_components(G)])
    connected_components_df = pd.DataFrame({'Solution_clusters': comps, 'Lens': lens}).sort_values(by='Lens', ascending=False)
    
    for i, (_, row) in enumerate(connected_components_df.iloc[:10].iterrows()):
        co = list(row["Solution_clusters"]) 
        min_loss_idx = sols.loc[co]["LOSS_VAL"].idxmin()
        
        if min_loss_idx in df_sil_ind:
            name_of_sol = str(min_loss_idx) + "_top_sil"
        elif min_loss_idx in df_comps:
            name_of_sol = str(min_loss_idx) + "_graph_component"
        
        temp_dir = dest_dir+"temp"
        plot_all_2(data,extra,sols.loc[min_loss_idx], os.path.join(temp_dir,name_of_sol),version=version)
    
    extract_summ(temp_dir,dest_dir)

def plot_top_sil(df_sols,data,extra,dir_name,version = 2):
    for i in list(df_sols.sort_values(by="LOSS_VAL")[0:10].index):
        plot_all_2(data,extra,df_sols.loc[i], os.path.join(dir_name,str(i)),version=version)

def load_sols_create_graph(sol_dir, dist_dir):
    import networkx as nx
    import numpy as np
    ## Load solutions and distances  
    df_sols = load_solution_folder("individual_solutions_from_all\\" + sol_dir)
    df_sols['Sub_tot'] = df_sols.apply(lambda x: len(x['SUBJ_CLUST_TOT']), axis=1)
    dists = np.load("distances_from_all\\" + dist_dir)  
    
    ## Convert distances to similaty and set threshold
    sims = 1 - (dists + dists.T)
    sims[(sims < 0.8) | (sims == 1)] = np.nan
    
    # Create graph using the similarities
    G = nx.to_networkx_graph(sims)
    G.remove_edges_from([(a, b) for a, b, attrs in G.edges(data=True) if np.isnan(attrs["weight"])])
    G.remove_nodes_from(list(nx.isolates(G)))
    
    # Create dataframe from graph of all connected components:
    comps, lens = zip(*[(c, len(c)) for c in nx.connected_components(G)])
    connected_components_df = pd.DataFrame({'Solution_clusters': comps, 'Lens': lens}).sort_values(by='Lens', ascending=False)

    return G, df_sols, connected_components_df


def plot_components(df_s, cc_df, dir_name, data, extra, version=2):
    from solution_plotting import plot_all_2
    # Create directory where connected components are stored
    os.makedirs(dir_name, exist_ok=True)

    # Select the 10 biggest components in the graph and plot solutions
    for i, (_, row) in enumerate(cc_df.iloc[:10].iterrows()):
        sols = row["Solution_clusters"]

        # Create folder to store the N sized components
        os.makedirs(f"{dir_name}/{len(sols)}", exist_ok=True)
        
        # For each solution in a component plot them in separate folders
        for j in list(sols)[:10]:
            plot_all_2(data, extra, df_s.loc[j], f"{dir_name}/{len(sols)}/{j}", version=version)

def load_solution_folder(sol_dir):
    import re
    import pandas as pd
    # Get a list of all files in the solution folder
    sol_files = [f for f in os.listdir(sol_dir) if os.path.isfile(os.path.join(sol_dir, f))]

    # Read in each file as a DataFrame and add a new column for the index
    dfs = [pd.DataFrame([pd.read_pickle(os.path.join(sol_dir, f))]).assign(index_new=int(re.search(r'\d+', f).group())) for f in sol_files]

    # Concatenate all DataFrames into one and set the index to the new column
    df = pd.concat(dfs, axis=0, ignore_index=True).astype({'index_new': int}).set_index('index_new', drop=True)
    return df



def plot_all_2(data_folder,extra_folder,pickle_file,save_dir,version=2):

    os.makedirs(save_dir, exist_ok=True)
    data = process_data(int(pickle_file["COND_REM"]), data_folder, extra_folder) 
    # Determine how many colors to add based on version
    add_colors = 2 if version == 2 else 0
    n_colors = len(pickle_file["COND_CLUST_TOT"]) + add_colors if pickle_file["COND_ALG"] == "db" else pickle_file["COND_CLUST_TOT"] + add_colors
    cols = generate_colors(int(n_colors))        

    name_of_CDGs, _, cdg_memberships = CDG_plot_2(data,pickle_file,cols["rgb"],save_dir=save_dir,version=version)

    subj_memb = pickle_file["SUBJ_CLUST_MEM"]
    for i in np.unique(subj_memb):
        subjects_sankey_2(cdg_memberships, subj_memb, data["num_time_points"],
                            name_of_CDGs,cols["big_rgb"], clus_num = i, font_size = 20, save_dir = os.path.join(save_dir, "Subject_Cluster_"+str(i)))
        
    subjects_sankey_2(cdg_memberships, subj_memb, data["num_time_points"],
                        name_of_CDGs,cols["big_rgb"], clus_num = None, font_size = 20,save_dir = os.path.join(save_dir, "All_subjects"))
    
    solutionSummary = os.path.abspath(os.path.join(save_dir, str(pickle_file.name) + "_summary" +'.' + "png"))
    headerTMPSummary = os.path.abspath(os.path.join(save_dir, 'tmp.' + "png"))

    composeImage_2(solutionSummary, headerTMPSummary, save_dir, pickle_file.to_frame().T)
    for filename in os.listdir(save_dir):
        if "summary" not in filename:
            os.remove(os.path.join(save_dir, filename))

    
def generate_colors(n): 
    colors = distinctipy.get_colors(n, [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (0, 0, 0),(1, 1, 0)], rng=54)
    return {"rgb": colors[::-1], "big_rgb": [distinctipy.get_rgb256(i) for i in colors][::-1]}

def score_val(data,clus,disease,assignments,pri):
    clust_ratio = data[assignments==clus][disease].value_counts()
    clust_size = data[assignments==clus][disease].size
    tot_ratio = data[disease].value_counts()
    tot_size = data[disease].size
    if len(clust_ratio) == 1 and clust_ratio.index[0] == "None":
        score = 0
    elif len(clust_ratio) == 1 and clust_ratio.index[0] == "Diagnosed":
        score = 10
    elif pri == True: 
        score = (clust_ratio.Diagnosed/clust_size)/(tot_ratio.Diagnosed/tot_size)
        print("Cluster:",clus)
        print("Disease:",disease)
        print("Cluster Ratio: ",clust_ratio.Diagnosed,"/",clust_size,"\n",clust_ratio[1]/clust_ratio[0])
        print("Total Ratio: ",tot_ratio.Diagnosed,"/",tot_size,"\n",tot_ratio[1]/tot_ratio[0])
        print("Score: ",score)
        print(clust_ratio)
        print()
    else:
        score = (clust_ratio.Diagnosed/clust_size)/(tot_ratio.Diagnosed/tot_size)
    
    return score

def CDG_plot_2(data,df_pk, cols,fig_size = None, save_dir = None,version=2):

    # data: dataframe, where rows:timepoints and columns: conditions
    # conditions: list of conditions that are a subset of the conditions in the dataset
    # cond_cl: condition cluster assignments
    
    ## Perform condition clustering to get the dataframes without exits and deaths
    if df_pk["COND_ALG"] == "km":
        tot_cond_clusts = int(df_pk["COND_CLUST_TOT"])
        cdg_clus = condition_clus_2(data["data"],df_pk["COND_ALG"],data["num_time_points"],df_pk["LOSS_TYPE"],df_pk["MCA"], cond_clusts=tot_cond_clusts,version=version)
    else:
        cdg_clus = condition_clus_2(data["data"],df_pk["COND_ALG"],data["num_time_points"],df_pk["LOSS_TYPE"],df_pk["MCA"],eps_cond=df_pk["COND_EPS"],min_s_cond=df_pk["COND_MINS"],version=version)
    
    ## All this is exluding the extra data:

    cond_cl = cdg_clus["up_labels_conds"]
    conditions = cdg_clus["lists_of_conditions"]
    
    height, width = fig_size if fig_size is not None else (9, 7)
    
    cdg_scores = pd.DataFrame(columns=conditions) # Dataframe to store the CDG scores and conditions for each CDG
    top_scores_dis_list = []
    
    for i in np.unique(cond_cl): 

        scores = [score_val(cdg_clus["df_excl_extra"], i, j, cond_cl, False) for j in conditions]
        normal_scores = np.array(scores) / np.linalg.norm(scores)
        df = pd.Series(data = normal_scores, index=conditions).sort_values(ascending=True)
        cdg_scores = cdg_scores.append(df.to_frame().T)
        figure, axes = plt.subplots(nrows=1, ncols=1)
        df.plot.barh(figsize=(height,width),color=cols[i],subplots=False,ax=axes)
        if i == 0 and df_pk["COND_ALG"] == "db" and df_pk["OUTLIER_CDG"] == True:
            axes.set_title("Outlier CDG", fontsize=16)
            top_scores_dis_list.append("Outlier_CDG")
        else:
            axes.set_title(f"Disease Group {i+1}: {df.index[-1]}", fontsize=16)
            top_scores_dis_list.append(df.index[-1])
        plt.tight_layout()
        figure.savefig(os.path.join(save_dir, f"_CDG_{i}.png"), facecolor='white', transparent=False)
        plt.close(figure)
    
    if version == 2:
        top_scores_dis_list += ["Death", "Exit"]
    
    return top_scores_dis_list, cdg_scores, cdg_clus["full_labels"]

def subjects_sankey_2(cond_cl,subj_cl,seq_len,conditions,color_list,clus_num = None, save_dir = None,fig_size = None, font_size = None):

    import plotly.graph_objects as go
    
    n_tile, l_tile = [np.tile([f"rgba{tuple(i + (alpha,))}" for i in color_list], seq_len) for alpha in (0.8, 0.4)]

    clust_seqs = np.reshape(cond_cl, (-1, seq_len))
    if clus_num is not None:
        clust_seqs = clust_seqs[subj_cl == clus_num]

    n = len(conditions)

    tr1, tr2, values, link_col = [], [], [], [] # Initial Stage, Final Stage, Counts of transitions, Colors of the specific transitions 
    
    for i in range(seq_len-1):
        trns = np.array([str(x) + ',' + str(y) for x, y in zip(clust_seqs[:, i], clust_seqs[:, i+1])])
        uniq_t, counts = np.unique(trns, return_counts=True)
        values += counts.tolist()
        
        tr1.extend([int(t.split(',')[0]) + n*i for t in uniq_t])
        tr2.extend([int(t.split(',')[1]) + n*(i+1) for t in uniq_t])
        link_col.extend(np.array(l_tile)[[int(t.split(',')[0]) + n*(i+1) for t in uniq_t]])

    fig = go.Figure(data=[go.Sankey(
        
                    node = dict(pad = 15,
                                thickness = 20,
                                line = dict(color = "black", width = 0.5),
                                label = np.tile(conditions,seq_len),
                                color = np.tile(n_tile,seq_len)),

                    link = dict(source = tr1,
                                target = tr2,
                                value = values,
                                color = link_col))])
    
    wid, heig = (fig_size or (2000, 700))
    font = font_size if font_size else 20
       
    name_of_cluster = f"Subject Cluster {clus_num}" if clus_num is not None else "All sequences"
    fig.update_layout(title_text=f"{name_of_cluster} Size: {len(clust_seqs)}", font_size=font, width=wid, height=heig)
    
    if save_dir is not None:
        fig.update_layout(width=wid, height=heig)
        fig.write_image(str(save_dir)+".png")

### FUNCTIONS FOR SUMMARY IMAGES:

def loadSolutionsHyperParameters(fileNameCSV):
    df_columnNames = ["COND_REM", "ALPHA", "MCA", "COND_CLUST_TOT", "COND_MEMB_PROP", "SUBJ_CLUST_TOT", "SUBJ_CLUST_PROP"]
    df = pd.read_csv(fileNameCSV, delimiter=',')
    dfExtract = df[df_columnNames]
    return dfExtract

def countImagesWithPrefix(prefix, dirs):
    nCount = 0
    for file in dirs:
        if fnmatch.fnmatch(file, prefix + '*.' + "png"):
            nCount = nCount + 1
    return nCount 

def countImages(solutionFolder):
    prefixCDGs = "_CDG_"
    prefixSubjectClusters = "Subject_Cluster_"
    prefixAllClusters = "All_subjects"

    listSolutions = os.listdir(solutionFolder)
    nCDGs = countImagesWithPrefix(prefixCDGs, listSolutions)
    nSubjectClusters = countImagesWithPrefix(prefixSubjectClusters, listSolutions)
    nAllSubjects = countImagesWithPrefix(prefixAllClusters, listSolutions)
    return { 'CDGs' : nCDGs, 'SCs' : nSubjectClusters, 'all': nAllSubjects }

def isThereOutlierCluster(prefix, solutionFolder):
    dirs = os.listdir(solutionFolder)
    for file in dirs:
        if fnmatch.fnmatch(file, prefix + '-1.' + "png"):
            return 1
    return 0

def getImageSizesWithPrefix(prefix, nImages, solutionFolder):
    listImgPaths = []
    imgSize = [0 , 0]
    maxW = 0
    maxH = 0
    nStart = 0
    bOutlier = isThereOutlierCluster(prefix, solutionFolder)
    if (bOutlier) : 
        nStart = -1
    for i in range(nStart, nStart + nImages):
        imPath = os.path.abspath(os.path.join(solutionFolder, prefix + str(i) + '.' + "png"))
        im = Image.open(imPath)
        imgSize[0] = im.size[0]
        imgSize[1] = im.size[1]
        if (imgSize[0] > maxW):
            maxW = imgSize[0]
        if (imgSize[1] > maxH):
            maxH = imgSize[1]
        listImgPaths.append(imPath)
    return [ listImgPaths, maxW, maxH ] 

def calculateImageSize(nImages, solutionFolder):
    prefixCDGs = "_CDG_"
    prefixSubjectClusters = "Subject_Cluster_"
    w = 0
    h = 0
    nCDGs = nImages['CDGs']
    nSCs = nImages['SCs']
    nCDGImgPerRow = 1
    nSCImgPerRow = 1
    # CDGs
    [listCDGImgPaths, maxCDGW, maxCDGH] = getImageSizesWithPrefix(prefixCDGs, nImages['CDGs'], solutionFolder)
    # subject clusters
    [listSCImgPaths, maxSCW, maxSCH] = getImageSizesWithPrefix(prefixSubjectClusters, nImages['SCs'], solutionFolder)
    w = max(maxCDGW, maxSCW)
    if (w == maxCDGW):
        nSCImgPerRow = maxCDGW // maxSCW
        h = nCDGs * maxCDGH # one CDG per row
        h = h + ceil(nSCs / nSCImgPerRow) * maxSCH
        h = h + maxSCH # all subjects (same as subject cluster img dimensions)
    else:
        nCDGImgPerRow = maxSCW // maxCDGW
        h = nSCs * maxSCH 
        h = h + ceil(nCDGs / nCDGImgPerRow ) * maxCDGH
        h = h + maxSCH # all subjects (same as subject cluster img dimensions)
    return [w, h, nCDGImgPerRow, nSCImgPerRow, listCDGImgPaths, listSCImgPaths ]

def getImageSizesWithPrefix2(prefix, nImages, solutionFolder):
    listImgPaths = []
    imgSize = [0 , 0]
    maxW = 0
    maxH = 0
    area = 0
    nStart = 0
    bOutlier = isThereOutlierCluster(prefix, solutionFolder)
    if (bOutlier) : 
        nStart = -1
    for i in range(nStart, nStart + nImages):
        imPath = os.path.abspath(os.path.join(solutionFolder, prefix + str(i) + '.' + "png"))
        im = Image.open(imPath)
        imgSize[0] = im.size[0]
        imgSize[1] = im.size[1]
        area = area + imgSize[0] * imgSize[1]
        if (imgSize[0] > maxW):
            maxW = imgSize[0]
        if (imgSize[1] > maxH):
            maxH = imgSize[1]
        listImgPaths.append(imPath)
    return [ listImgPaths, maxW, maxH , area ] 

def calculateImageSize2(nImages, solutionFolder):
    K_SCALEFACTORW = 2
    prefixCDGs = "_CDG_"
    prefixSubjectClusters = "Subject_Cluster_"
    w = 0
    h = 0
    nCDGs = nImages['CDGs']
    nSCs = nImages['SCs']
    nCDGImgPerRow = 1
    nSCImgPerRow = 1
    # CDGs
    [listCDGImgPaths, maxCDGW, maxCDGH, totAreaCDG] = getImageSizesWithPrefix2(prefixCDGs, nImages['CDGs'], solutionFolder)
    # subject clusters
    [listSCImgPaths, maxSCW, maxSCH, totAreaSC] = getImageSizesWithPrefix2(prefixSubjectClusters, nImages['SCs'], solutionFolder)
    # the 3rd term assumes all subject cluster images are the same size and that the 'all subjects' is the same size
    totArea = totAreaCDG + totAreaSC + totAreaSC/nImages['SCs'] 
    idealH = sqrt(3 * totArea / 4)
    idealW = 4 * idealH / 3   # let's use this value as an estimate
    
    w = ceil(idealW * K_SCALEFACTORW)    
    
    # calculate nCDGPerRow
    nCDGImgPerRow = w // maxCDGW
    nCDGTotRows = ceil(nImages['CDGs'] / nCDGImgPerRow)
    h = nCDGTotRows * maxCDGH
    # calculate nSCPerRow
    nSCImgPerRow = w // maxSCW
    nSCTotRows = ceil(nImages['SCs'] / nSCImgPerRow)
    h = h + nSCTotRows * maxSCH
    # add to the height one extra row for all subjects cluster (assumes same as subject cluster img dimensions)
    h = h + maxSCH
    # if (w == maxCDGW):
    #     nSCImgPerRow = maxCDGW // maxSCW
    #     h = nCDGs * maxCDGH # one CDG per row
    #     h = h + ceil(nSCs / nSCImgPerRow) * maxSCH
    #     h = h + maxSCH # all subjects (same as subject cluster img dimensions)
    # else:
    #     nCDGImgPerRow = maxSCW // maxCDGW
    #     h = nSCs * maxSCH 
    #     h = h + ceil(nCDGs / nCDGImgPerRow ) * maxCDGH
    #     h = h + maxSCH # all subjects (same as subject cluster img dimensions)
    return [w, h, nCDGImgPerRow, nSCImgPerRow, listCDGImgPaths, listSCImgPaths ]


def pasteListImages(composedImage, nImgPerRow, listImages, x, y):
    nCDGsPasted = 0
    height = 0
    for imgPath in listImages :
        # imgSize = listCDGImgSizes[i]
        im = Image.open(imgPath)
        imgH = im.height
        composedImage.paste(im, (x, y))
        nCDGsPasted = nCDGsPasted + 1
        if (nCDGsPasted != nImgPerRow) :
            (x, y) = (x + im.width, y)
        else:
            (x, y) = (0, y + imgH)
            nCDGsPasted = 0
    if nImgPerRow == 1:
        y = y - imgH
    return [composedImage, 0, y + imgH]

def composeImage_2(solutionSummary, headerTMPSummary, solutionFolder, df):
    import dataframe_image as dfi
    prefixAllClusters = "All_subjects"
    nCDGSCImages = countImages(solutionFolder)
    [w, h, nCDGImgPerRow, nSCImgPerRow, listCDGImgPaths, listSCImgPaths ] = calculateImageSize2(nCDGSCImages, solutionFolder)
    (x, y) = (0, 0)
    try:
        composedImagePlots = Image.new("RGBA", (w, h), color="white")
        # CDGs
        [composedImagePlots, x, y] = pasteListImages(composedImagePlots, nCDGImgPerRow, listCDGImgPaths, x, y)
        # all subjects
        listImgPath = [os.path.abspath(os.path.join(solutionFolder, prefixAllClusters + '.' + "png"))]
        [composedImagePlots, x, y] = pasteListImages(composedImagePlots, 1, listImgPath, x, y)
        [composedImagePlots, x, y] = pasteListImages(composedImagePlots, nSCImgPerRow, listSCImgPaths, x, y)
        composedImagePlots.save(solutionSummary)
        df.dfi.export(headerTMPSummary, fontsize=10, dpi=450)
        imHead = Image.open(headerTMPSummary)
        imImages = Image.open(solutionSummary)
        w = imHead.width + imImages.width
        h = imHead.height + imImages.height
        finalImage = Image.new("RGBA", (w, h), color="white")
        finalImage.paste(imHead, (0,0))
        finalImage.paste(imImages, (0, imHead.height))
        finalImage.save(solutionSummary)
    except OSError:
        print("error generating summary image", solutionSummary)
    return 


