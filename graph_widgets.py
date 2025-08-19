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
from graph_analysis import *

def widget_view_graph():

    SNAC_early = os.path.join("snack_early_stop","solution_indiv")
    SNAC_early_dist = os.path.join("snack_early_stop","all_dists.npy")

    CARE75_early = os.path.join("CARE75_opt","solution_indiv")
    CARE75_early_dist = os.path.join("CARE75_opt","all_dists.npy")

    dataset_dropdown = widgets.Dropdown(
        options=['CARE75', 'SNACK'],
        value='SNACK',
        description='Dataset:',
        disabled=False)
    
    button_dataset = widgets.Button(description="Select Dataset")
    display(widgets.HBox([dataset_dropdown, button_dataset]))

    # dataset_dropdown.observe(on_dataset_dropdown_change, names='value')

    def on_button_dataset_clicked(b):
        clear_output(wait=True)  # Clear previous output
        display(widgets.HBox([dataset_dropdown, button_dataset]))

        global df_sols, dist_dir, data, extra
        if dataset_dropdown.value == 'CARE75':
            care75_solutions = load_solution_folder(CARE75_early)
            df_sols = care75_solutions
            dist_dir = CARE75_early_dist
            data = "care75_full"
            extra = "care75_full_extra"

        elif dataset_dropdown.value == 'SNACK':
            snack_solutions = load_solution_folder(SNAC_early)
            df_sols = snack_solutions
            dist_dir = SNAC_early_dist
            data = "data"
            extra = "extra"

        subj_cluster_dropdown = widgets.IntRangeSlider(
        # the value of the slider is between the max and minimum total subject clusters in the solutions
        value = [df_sols["Sub_tot"].values.min(), df_sols["Sub_tot"].values.max()] if df_sols is not None else [0, 1],  # Initial value
        min=df_sols["Sub_tot"].values.min() if df_sols is not None else 0,  # Minimum value
        max=df_sols["Sub_tot"].values.max() if df_sols is not None else 1,  # Maximum value
        step=1,  # Step size
        description='Subject Clusters:',
        orientation='horizontal'
    )

        # widget to select number of HMM states: with the slider values being between the max and minimum total HMM states in the solutions

        hmm_states_dropdown = widgets.IntRangeSlider(
            value=[df_sols["HMM_S"].values.min(), df_sols["HMM_S"].values.max()] if df_sols is not None else [0, 1],  # Initial value
            min=df_sols["HMM_S"].values.min() if df_sols is not None else 0,  # Minimum value
            max=df_sols["HMM_S"].values.max() if df_sols is not None else 1,  # Maximum value
            step=1,  # Step size
            description='HMM States:',
            orientation='horizontal'
        )

        cdg_threshold = widgets.FloatRangeSlider(
            value=[df_sols["KM"].values.min(), df_sols["KM"].values.max()] if df_sols is not None else [0, 1],  # Initial range values
            min=df_sols["KM"].values.min() if df_sols is not None else 0,           # Minimum value
            max=df_sols["KM"].values.max() if df_sols is not None else 1,           # Maximum value
            step=1,         # Step size
            description= "EGs:",
            orientation='horizontal'
        )
        
        subj_outliers = widgets.FloatRangeSlider(
        value=[df_sols["subj_outl"].values.min(), df_sols["subj_outl"].values.max()] if df_sols is not None else [0, 1],  # Initial range values
        min=df_sols["subj_outl"].values.min() if df_sols is not None else 0,           # Minimum value
        max=df_sols["subj_outl"].values.max() if df_sols is not None else 0,              # Maximum value
        step=10,         # Step size
        description="Outliers",
        orientation='horizontal'
        )

        # Create dropdown widgets for selecting plot parameters
        threshold_dropdown = widgets.FloatSlider(
            value=0.9,
            min=0.05,
            max=1.0,
            step=0.05,
            description='Threshold:'
        )

        solution_count_dropdown = widgets.IntSlider(
            value=40,
            min=1,
            max=len(df_sols) if df_sols is not None else 1,
            step=1,
            description='Solutions:'
        )

        k_param = widgets.FloatSlider(
            value=0.1,
            min=0.001,
            max=1,
            step=0.001,
            description='graph k:'
        )
        
        # Create a button widget for plotting
        plot_button = widgets.Button(description='Plot')
        save_button = widgets.Button(description='Save Graph')
        no_graph_button = widgets.Button(description='Plot No Graph')
        plot_solutions_button = widgets.Button(description='Plot All Solutions')

        # Output area to display plots
        output = widgets.Output()
        
        def on_save_button_clicked(b):
            plot_weighted_graph_components_colored(dist_dir, threshold_dropdown.value, df_sols, solution_count_dropdown.value, k_param.value,
                                                    save_fig=True, CDG_threshold = cdg_threshold.value, outlier_total = subj_outliers.value,
                                                    HMM_states_selection = hmm_states_dropdown.value, subj_cluster_selection = subj_cluster_dropdown.value)
            
        # Define a function to handle button click event
        def on_plot_button_clicked(b):
            with output:
                clear_output(wait=True)  # Clear previous output
                plot_weighted_graph_components_colored(dist_dir, threshold_dropdown.value, df_sols, solution_count_dropdown.value, k_param.value, CDG_threshold = cdg_threshold.value,
                                                        outlier_total = subj_outliers.value,
                                                        HMM_states_selection = hmm_states_dropdown.value, subj_cluster_selection = subj_cluster_dropdown.value)
                
        def on_no_graph_button(b):
            plot_solutions_no_graph(df_sols, solution_count_dropdown.value, data, extra, CDG_threshold = cdg_threshold.value, outlier_total = subj_outliers.value,
                                                    HMM_states_selection = hmm_states_dropdown.value, subj_cluster_selection = subj_cluster_dropdown.value)

        def on_plot_solutions_clicked(b):
            with output:
                clear_output(wait=True)  # Clear previous output
            different_threhold_plots(df_sols, solution_count_dropdown.value, threshold_dropdown.value, dist_dir, data,extra, CDG_threshold = cdg_threshold.value,
                                    outlier_total = subj_outliers.value)

        # Connect the button to the click event handler
        plot_button.on_click(on_plot_button_clicked)
        save_button.on_click(on_save_button_clicked)
        no_graph_button.on_click(on_no_graph_button)
        plot_solutions_button.on_click(on_plot_solutions_clicked)
        

        # Display the dropdowns, button, and output area
        top_row_buttons = widgets.HBox([threshold_dropdown, solution_count_dropdown, cdg_threshold, subj_outliers])
        hmm_and_subj_sliders = widgets.HBox([subj_cluster_dropdown, hmm_states_dropdown])
        bottom_row_buttons = widgets.HBox([plot_button, save_button, plot_solutions_button, no_graph_button])
        display(widgets.VBox([top_row_buttons, hmm_and_subj_sliders, bottom_row_buttons, k_param]))
        display(output)

    button_dataset.on_click(on_button_dataset_clicked)

def plot_weighted_graph_components_colored(dist_dir,threshold,sols,solution_count,k_param,save_fig=False,save_dir=None, CDG_threshold = False, outlier_total = False, HMM_states_selection = False, subj_cluster_selection = False):

    print("Number of solutions before filtering: ", len(sols))

    cdg_value_range = sols.KM
    outlier_range = sols.subj_outl
    HMM_range = sols.HMM_S
    subj_range = sols.Sub_tot
    
    fig, ax = plt.subplots(2, 2, figsize=(8, 8))
    ax[0, 0].hist(cdg_value_range, bins=20)
    ax[0, 0].set_xlabel('EG Value Range')
    ax[0, 0].set_ylabel('Frequency')
    ax[0, 1].hist(outlier_range, bins=20)
    ax[0, 1].set_xlabel('Outlier Range')
    ax[0, 1].set_ylabel('Frequency')
    ax[1, 0].hist(HMM_range, bins=20)
    ax[1, 0].set_xlabel('HMM Range')
    ax[1, 0].set_ylabel('Frequency')
    ax[1, 1].hist(subj_range, bins=20)
    ax[1, 1].set_xlabel('Subject Range')
    ax[1, 1].set_ylabel('Frequency')
    fig.tight_layout()
    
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
        
    sub_id = np.array(list(sols.sort_values(by="loss")[0:solution_count].index))
    dists = np.load(dist_dir)[sub_id][:, sub_id]

    sims = 1 - (dists + dists.T)
    sims_nan = sims.copy()

    sims_nan[(sims_nan < threshold) | (sims_nan == 1)] = np.nan

    sims[(sims < threshold)]  = 0.01
    sims[sims == 1] = 0
    
    G = create_graph(sims,sub_id) # Graph for finding connected components 
    G_comp = create_graph(sims_nan,sub_id) # Graph for plotting 

    con_comps = list(nx.connected_components(G_comp))

    if con_comps:  # Check if any connected components are found
        comps, lens = zip(*[(c, len(c)) for c in con_comps])
        con_df = pd.DataFrame({'Sols': comps, 'Lens': lens}).sort_values(by='Lens', ascending=False)
        sets_components = list(con_df["Sols"].values)
    else:
        sets_components = []  # No components found, set to empty list


    ## Plot unconnected components loss against the components values:

    sol_id = sols.sort_values(by="loss")[0:solution_count].index

    unconnected_nodes = [node for node in sol_id if all(node not in comp for comp in con_df['Sols'])]

    # comps, lens = zip(*[(c, len(c)) for c in nx.connected_components(G_comp)])
    # con_df = pd.DataFrame({'Sols': comps, 'Lens': lens}).sort_values(by='Lens', ascending=False)
    # sets_components = list(con_df["Sols"].values)

    node_cols = make_cols(len(sets_components)+1)["cdg"] # The reason we make +1 colors is for the isolated elements 

    num_components = len(sets_components)

    # --- Plot for connected components ---

    x_values = []
    y_values = []
    color_values = []
    labels = []

    for i, component in enumerate(sets_components):

        color = node_cols[i]

        component_list = list(component)  # Convert the set to a list
        component_losses = sols.loc[component_list, "loss"]  # Access loss values using the list

        # Get indices of 5 lowest loss values (or fewer if component has fewer than 5 solutions)
        sorted_indices = component_losses.nsmallest(5).index
        
        for sol in component:
            x_values.append(i)  # x-axis denotes the component
            y_values.append(sols.loc[sol, "loss"])  # y-axis uses the loss value
            color_values.append(color)  # Assign corresponding color for each component

        # Store labels for the 5 lowest loss values
        for sol in sorted_indices:
            labels.append((i, sols.loc[sol, 'loss'], sol))  # (x position, y position, label)

    # --- Plot for unconnected nodes ---

    x_values_unconnected = []
    y_values_unconnected = []
    col_unconn = []

    for sol in unconnected_nodes:
        x_values_unconnected.append(len(sets_components))  # Assign them all to a single component index
        y_values_unconnected.append(sols.loc[sol, "loss"])
        col_unconn.append(node_cols[-1])

    # Create a DataFrame for the unconnected nodes
    unconnected_df = pd.DataFrame({
        'Component': [len(sets_components)] * len(unconnected_nodes),
        'Loss': y_values_unconnected,
        'Label': [sol for sol in unconnected_nodes]
    })

    # Select the 5 lowest loss values for labeling (from unconnected nodes)
    lowest_unconnected = unconnected_df.nsmallest(5, 'Loss')

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={'width_ratios': [3, 1]}, facecolor='white')

    # Left subplot for connected components (wider)
    axes[0].scatter(x_values, y_values, c=color_values, s=100)
    axes[0].set_xlabel('Component')
    axes[0].set_ylabel('Loss Value')
    axes[0].set_title('Scatter Plot of Components vs Loss Values')
    axes[0].set_xticks(np.arange(len(sets_components)))
    axes[0].set_xticklabels([f'Comp {i}' for i in range(len(sets_components))])

    # Invert the y-axis for the connected components plot
    axes[0].invert_yaxis()

    # Adding labels for the 5 lowest loss values
    for x, y, label in labels:
        axes[0].text(x, y, str(label), fontsize=15, ha='right', color='black')

    # Right subplot for unconnected nodes (thinner)
    axes[1].scatter(x_values_unconnected, y_values_unconnected, c=col_unconn, s=100)
    axes[1].set_xlabel('Unconnected Nodes')
    axes[1].set_ylabel('Loss Value')
    axes[1].set_xticks([])
    axes[1].set_title('Scatter Plot of Unconnected Nodes vs Loss Values')

    # Invert the y-axis for the unconnected nodes plot
    axes[1].invert_yaxis()

    # Adding labels for the lowest loss values in unconnected nodes
    for _, row in lowest_unconnected.iterrows():
        axes[1].text(row['Component'], row['Loss'], row['Label'], fontsize=15, ha='right')

    # Set up the layout
    plt.tight_layout()
    plt.grid(False)

    filename_scatter = "scatter_components_loss.png"

    # Save or show the figure
    if save_fig:
        if save_dir is not None:
            plt.savefig(Path(save_dir) / filename_scatter)
            plt.close()
        else:
            plt.savefig(filename_scatter)
            plt.close()
    else:
        plt.show()

    ## CHANGE THE SIZE OF THE NODES 
    ## ADD THE ARGUMENT FOR THE SIZE OF THE NODES TO THE FUNCTION

    def plot_graph_weight(G, sets_components):

        color_map = []

        for node in G.nodes:
            color = node_cols[-1]
            for idx, node_set in enumerate(sets_components):
                if node in node_set:
                    color = node_cols[idx]
                    break
            color_map.append(color)

        elarge = [(u, v) for (u, v, d) in G.edges(data=True) if d["weight"] > threshold]
        esmall = [(u, v) for (u, v, d) in G.edges(data=True) if d["weight"] <= 0.03]

        pos = nx.spring_layout(G, k = k_param,seed=7)  # positions for all nodes - seed for reproducibility

        fig, ax  = plt.subplots(figsize=(15,15), facecolor='white')
        
        nx.draw_networkx_nodes(G, pos, node_size=700, ax=ax, node_color=color_map)

        ## ADD THE ARGUMENT FOR THE SIZE OF THE NODES TO THE FUNCTION

        nx.draw_networkx_edges(G, pos, edgelist=elarge, width=2, alpha=1, ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=esmall, width=6, alpha=0.006, edge_color="k", style="dashed", ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=20, font_family="sans-serif", ax=ax)
                
        # Create custom legend for node colors
        legend_labels = ['Component {}'.format(i) for i in range(len(node_cols))]
        legend_handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=10) for color in node_cols]
        ax.legend(legend_handles, legend_labels, loc='upper right')
        ax.set_title(f"EG range:[{int(sols['KM'].min())}:{int(sols['KM'].max())}], \
                        Outlier range: [{int(sols['subj_outl'].min())}:{int(sols['subj_outl'].max())}], \
                        HMM states: [{int(sols['HMM_S'].min())}:{int(sols['HMM_S'].max())}], \
                        Subject range: [{int(sols['Sub_tot'].min())}:{int(sols['Sub_tot'].max())}], \
                        Threshold: {threshold} \
                        Total Solutions: {len(sub_id)}")

        filename = f"graph_plot_thresh_{threshold}_subset_{solution_count}.png"

        if save_fig == True:
            if save_dir is not None:
                plt.savefig(Path(save_dir) / filename)
                plt.close()
            else:
                plt.savefig(filename)
                plt.close()
        else:
            ax = plt.gca()
            ax.margins(0.08)
            plt.axis("off")
            plt.tight_layout()
            plt.show()
    
    plot_graph_weight(G,sets_components)

    ## Plot histograms of the parameters of the different connected

    # Plot of the different parameters of the solutions in the different components

    sets_components = list(con_df["Sols"].values)
    node_cols = make_cols(len(sets_components)+1)["cdg"]
    
    node_cols_with_value = [(col[0], col[1], col[2], 0.9) for col in node_cols]

    col_list = [f'rgba{row}' for row in node_cols_with_value] 
    
    ## create a large figure with subplots for each component where the number of subplots is determined based on the number of components
    
    for i, j in enumerate(con_df['Sols']):
        comp = sols[sols.index.isin(j)]
        fig, ax = plt.subplots(2, 2, figsize=(4,4))
        # set title of the entire figure to the name of the component 
        fig.suptitle(f"Component {i} Total solutions {len(j)}", fontsize=12)
        ax[0, 0].hist(comp["KM"], bins=20, color=node_cols[i])
        ax[0, 0].set_xlabel('CDG total')
        ax[0, 0].set_ylabel('Frequency')
        ax[0, 1].hist(comp["subj_outl"], bins=20, color=node_cols[i])
        ax[0, 1].set_xlabel('Outlier count')
        ax[0, 1].set_ylabel('Frequency')
        ax[1, 0].hist(comp["HMM_S"], bins=20, color= node_cols[i])
        ax[1, 0].set_xlabel('HMM states')
        ax[1, 0].set_ylabel('Frequency')
        ax[1, 1].hist(comp["Sub_tot"], bins=20, color= node_cols[i])
        ax[1, 1].set_xlabel('Subject Clusters')
        ax[1, 1].set_ylabel('Frequency')
        fig.tight_layout()
        plt.show()


def different_threhold_plots(sols, number_of_solutions, threshold, dist_dir, data, extra,
                            comp_subset = False, solutions_to_plot_count = True,
                            k_value_plot = 0.1, CDG_threshold = False, outlier_total = False,
                            HMM_states_selection = False, subj_cluster_selection = False):
    
    if outlier_total:
        outlier_lower, outlier_upper = outlier_total
        sols = sols[(sols['subj_outl'] >= outlier_lower) & (sols['subj_outl'] <= outlier_upper)]

    if HMM_states_selection:
        HMM_lower, HMM_upper = HMM_states_selection
        sols = sols[(sols['HMM_S'] >= HMM_lower) & (sols['HMM_S'] <= HMM_upper)]

    if subj_cluster_selection:
        subj_lower, subj_upper = subj_cluster_selection
        sols = sols[(sols['Sub_tot'] >= subj_lower) & (sols['Sub_tot'] <= subj_upper)]
    
    if CDG_threshold:
        CDG_lower, CDG_upper = CDG_threshold
        save_dir = f"{data}_subset_{number_of_solutions}_threshold_{threshold}"
        sols = sols[(sols['KM'] >= CDG_lower) & (sols['KM'] <= CDG_upper)]
    else:
        save_dir = f"{data}_subset_{number_of_solutions}_threshold_{threshold}"
            
    if os.path.exists(save_dir):
        save_dir = f"{data}_subset_{number_of_solutions}_threshold_{threshold}_Another"
        
    save_dir_PATH = Path(save_dir)

    os.makedirs(save_dir, exist_ok=True)

    subset_df = sols.sort_values(by="loss")[0:number_of_solutions]
    sol_id = subset_df.index

    dists = np.load(dist_dir)[sol_id][:, sol_id]
    sims = 1 - (dists + dists.T)
    sims[(sims < threshold) | (sims == 1)] = np.nan

    G = create_graph(sims,sol_id) # Graph for plotting 

    comps, lens = zip(*[(c, len(c)) for c in nx.connected_components(G)])
    comp_df = pd.DataFrame({'Solution_clusters': comps, 'Lens': lens}).sort_values(by='Lens', ascending=False)
    comp_df['Component Name'] = comp_df.index
    
    unconnected_nodes = [node for node in sol_id if all(node not in comp for comp in comp_df['Solution_clusters'])]
    uncon_df = pd.concat([pd.DataFrame({'Solution_clusters': [{node}], 'Lens': [1]}) for node in unconnected_nodes])
    for_csv = pd.concat([comp_df, uncon_df], ignore_index=True)
    
    connected_and_uncon = for_csv.copy()

    comp_count = len(comp_df) if not comp_subset else min(comp_subset, len(comp_df))
    comp_df = comp_df.iloc[:comp_count] if comp_subset else comp_df ## Selecting how many components to plot

    ## UNCONNECTED COMPONENTS:

    sets_components = list(comp_df["Solution_clusters"].values)
    node_cols = make_cols(len(sets_components)+1)["cdg"]
    
    node_cols_with_value = [(col[0], col[1], col[2], 0.9) for col in node_cols]

    col_list = [f'rgba{row}' for row in node_cols_with_value] 

    ## Plotting unconnnected components:

    file_path_unconnceted = save_dir_PATH / "Unconnected_solutions"

    for i in unconnected_nodes:
        plot_sanks_and_rest(subset_df.loc[i], data, extra, file_path_unconnceted, ver=2)

    unconnected_solutions = subset_df[subset_df.index.isin(unconnected_nodes)]

    uncon_sols = save_dir_PATH / "Unconnected_solutions_subj_sankey.png"

    sankey_for_labels(unconnected_solutions, unconnected_nodes, uncon_sols, "blue", "SUBJ_Sankey", data, extra, col_list[-1])

    uncon_sols = save_dir_PATH / "Unconnected_solutions_CDG_sankey.png"

    sankey_for_labels(unconnected_solutions, unconnected_nodes, uncon_sols, "red", "CDG_sankey", data, extra, col_list[-1])

    ## UNCONNECTED COMPONENTS:

    ## Plot the sankey diagrams for solutions from each component and all the solutions in the unconnected components:


    
    ## Violin plots:

    t5 = subset_df.sort_values("loss")
    all_cl = [subset_df.loc[list(comp_df.iloc[i]["Solution_clusters"])].sort_values("loss") for i in range(comp_count)]
    p = ["COND_REM","ALPHA","loss","MCA","HMM_S","total_CDGs","EPS_SUBJ","MIN_S_SUBJ","cond_int","subj_sil","subj_outl","Sub_tot"]
    data_all = [t5] + [unconnected_solutions] + all_cl

    fig, axes = plt.subplots(1, len(p), figsize=(30 * len(p), 15))

    fig.set_facecolor('white')
    
    for i, col in enumerate(p):
        data_viol = [com[col] for com in data_all]
        axes[i].violinplot(data_viol, showmeans=True)
        axes[i].set_title(col, fontsize=30)
        axes[i].set_xticks(range(1, len(data_viol) + 1))
        tick_labels_x = []

        for j, comp in enumerate(data_viol):
            if j == 0:
                tick_labels_x.append(f"All Solutions: {len(comp)}")
            elif j == 1:
                tick_labels_x.append(f"Unconnected Solutions: {len(comp)}")
            else:
                tick_labels_x.append(f"Component {j-2}: Solutions {len(comp)}")

        axes[i].set_xticklabels(tick_labels_x, fontsize=15)

        y_ticks = axes[i].get_yticks()
        tick_labels_y = [f"{tick:.4f}" for tick in y_ticks]
        axes[i].set_xticklabels(tick_labels_x, fontsize=30)
        axes[i].set_yticklabels(tick_labels_y, fontsize=30)  # Set y-axis tick label font size
        axes[i].set_facecolor('white')

    plt.tight_layout()  # Ensures the plots are nicely arranged
    plt.savefig(save_dir_PATH / "violin_plots.png")
    plt.close()

    for_csv['Average loss'] = for_csv['Solution_clusters'].apply(lambda clusters: subset_df[subset_df.index.isin(clusters)]['loss'].mean())
    for_csv['Mean CDGs'] = for_csv['Solution_clusters'].apply(lambda clusters: subset_df[subset_df.index.isin(clusters)]['KM'].mean())
    for_csv['Min CDGs'] = for_csv['Solution_clusters'].apply(lambda clusters: subset_df[subset_df.index.isin(clusters)]['KM'].min())
    for_csv['Max CDGs'] = for_csv['Solution_clusters'].apply(lambda clusters: subset_df[subset_df.index.isin(clusters)]['KM'].max())
    for_csv['Mean Sub Clust'] = for_csv['Solution_clusters'].apply(lambda clusters: subset_df[subset_df.index.isin(clusters)]['Sub_tot'].mean())
    for_csv['Min Sub Clust'] = for_csv['Solution_clusters'].apply(lambda clusters: subset_df[subset_df.index.isin(clusters)]['Sub_tot'].min())
    for_csv['Max Sub Clust'] = for_csv['Solution_clusters'].apply(lambda clusters: subset_df[subset_df.index.isin(clusters)]['Sub_tot'].max())
    for_csv = for_csv.sort_values(by='Average loss',ascending=True)
    for_csv.reset_index(drop=True).to_csv(save_dir_PATH / f"components_solutions_loss_{number_of_solutions}_{threshold}.csv", index=True)
    
    plot_weighted_graph_components_colored(dist_dir, threshold, sols, number_of_solutions, k_value_plot, save_fig=True, save_dir = save_dir)
    plot_different_components(subset_df, comp_df, save_dir, data, extra, unconnected_solutions)
       
    for i, j in enumerate(comp_df.sort_values(by="Lens", ascending=False)['Solution_clusters']):
        
        comp = subset_df[subset_df.index.isin(j)]
        
        full_path = save_dir_PATH / f"Subject_Cluster_Component_{i}_Total_solutions_{len(j)}.png"
        
        if data == "data":
            demo = pd.read_csv('snack_v1.csv',encoding='latin-1')

            for index, row in comp.iterrows():
                column_name = f'Solution_{index}'
                demo[column_name] = row["subj_mem"]

            # Plotting demographics by cluster using seaborn
            sns.set(style="whitegrid")
            fig, axes = plt.subplots(nrows=len(comp), ncols=4, figsize=(30, 8*len(comp)))

            for k, (ind, row) in enumerate(comp.iterrows()):

                sns.boxplot(data=demo, x=f'Solution_{ind}', y='age', ax=axes[k][0])
                axes[k][0].set_title(f'Age by Solution {ind}')

                # Plot Gender distribution by cluster
                sns.countplot(data=demo, x=f'Solution_{ind}', hue='sex', ax=axes[k][1])
                axes[k][1].set_title(f'Gender by Solution {ind}')

                # Plot Education distribution by cluster
                sns.countplot(data=demo, x=f'Solution_{ind}', hue='education', ax=axes[k][2])
                axes[k][2].set_title(f'Education by Solution {ind}')

                # Plot Education distribution by cluster
                sns.countplot(data=demo, x=f'Solution_{ind}', hue='civilstatus', ax=axes[k][3])
                axes[k][3].set_title(f'Civilstatus by Solution {ind}')

            full_path_demo = save_dir_PATH / f"Demographics_Cluster_Component_{i}_Total_solutions_{len(j)}.png"

            plt.tight_layout()
            plt.savefig(full_path_demo)
            plt.close()
             
        sankey_for_labels(comp, list(comp.index), full_path, "blue", "SUBJ_Sankey", data, extra, col_list[i])
        
        # sankeys for CDGs 
        
        full_path = save_dir_PATH / f"CDG_Component_{i}_Total_solutions_{len(j)}.png"
        
        sankey_for_labels(comp, list(comp.index), full_path, "red", "CDG_sankey", data, extra, col_list[i])
        
        progress_bar = tqdm(total=len(comp), unit=f"Component {i} Plotting solutions:")
    
        if solutions_to_plot_count == True:
            for k in range(len(comp)):
                
                progress_bar.set_description(f"Plotting {k + 1}")
                progress_bar.update(1)
                
                file_path = save_dir_PATH / f"Solutions_component_{i}"
                plot_sanks_and_rest(comp.iloc[k], data, extra, file_path, ver=2)
        else:
            for k in range(min(solutions_to_plot_count, len(comp))):
                file_path = save_dir_PATH / f"Solutions_component_{i}"
                plot_sanks_and_rest(comp.iloc[k],  data, extra, file_path, ver=2)
                
        progress_bar.close()