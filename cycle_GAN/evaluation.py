import typing

import numpy as np
import scanpy as sc
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.font_manager as font_manager
from matplotlib import rcParams
from sklearn.ensemble import RandomForestClassifier
import sklearn.metrics as metrics
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import pandas as pd
from scipy import sparse

from configparser import ConfigParser
#from evaluation.lisi import compute_lisi

output_dir = '/run/user/1000/gvfs/smb-share:server=10.238.78.59,share=math-nas-folder1/HiraokaGr/Tokuta/olympio/2025-06-04/results/'



# Set font family globally
#rcParams["font.family"] = "Atkinson Hyperlegible"
#rcParams.update({"font.size": 13})

def plot_tSNE(
    real: np.ndarray, fake: np.ndarray, output_dir: str
) -> typing.Tuple[np.ndarray, np.ndarray]:
    """
    Perform t-SNE embedding on real and fake cell data and save a scatter plot.

    Parameters
    ----------
    real : np.ndarray
        A NumPy array of real cell data with shape (n_real_cells, n_features).
    fake : np.ndarray
        A NumPy array of fake/generated cell data with shape (n_fake_cells, n_features).
    output_dir : str
        Path to the directory where the t-SNE plot image will be saved.
        If empty, the plot is not saved.

    Returns
    -------
    typing.Tuple[np.ndarray, np.ndarray]
        A tuple containing the 2D t-SNE embeddings of the real and fake data,
        in the form (real_embedding, fake_embedding).
    """
    matplotlib.rcParams.update({"font.size": 15})

    embedded_cells = TSNE().fit_transform(np.concatenate((real, fake), axis=0))

    real_embedding = embedded_cells[0 : real.shape[0], :]
    fake_embedding = embedded_cells[fake.shape[0] :, :]

    plt.clf()
    plt.figure(figsize=(8, 8))

    plt.scatter(
        real_embedding[:, 0],
        real_embedding[:, 1],
        c="blue",
        label="real",
        alpha=0.5,
    )

    plt.scatter(
        fake_embedding[:, 0],
        fake_embedding[:, 1],
        c="red",
        label="fake",
        alpha=0.5,
    )

    plt.grid(True)
    plt.legend(
        loc="lower left", numpoints=1, ncol=2, fontsize=15, bbox_to_anchor=(0, 0)
    )
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")

    if output_dir:
        plt.savefig(output_dir + "tSNE.png", format="png", dpi=300, bbox_inches="tight")
        print("t-SNE plot saved to", output_dir + "tSNE.png")

    return real_embedding, fake_embedding


from sklearn.metrics.pairwise import cosine_distances, euclidean_distances
from scipy.spatial import distance
import numpy as np


def compute_distances(
    real_cells: np.ndarray, fake_cells: np.ndarray, axis: int = 0
) -> typing.Tuple[float, float]:
    """
    Compute Euclidean and Cosine distances between the mean expression profiles of real and fake cells.


    Parameters
    ----------
    real_cells : np.ndarray
        A NumPy array representing real cell data (cells x features).
    fake_cells : np.ndarray
        A NumPy array representing fake cell data (cells × features).
    axis : int, optional
        Axis along which to compute the mean expression (default is 0, meaning across cells), by default 0

    Returns
    -------
    typing.Tuple[float, float]
        A tuple containing:
        - Euclidean distance between the mean expression profiles.
        - Cosine distance between the mean expression profiles.
    """

    # calculate mean expression across cells
    fake_mean_expression = np.mean(fake_cells, axis=axis).reshape(1, -1)
    real_mean_expression = np.mean(real_cells, axis=axis).reshape(1, -1)
    return (
        euclidean_distances(fake_mean_expression, real_mean_expression).item(),
        cosine_distances(fake_mean_expression, real_mean_expression).item(),
    )


def compute_RF_AUROC(
    real_cells: np.ndarray,
    fake_cells: np.ndarray,
    output_dir: str,
    n_components: int = 50, plot=False) -> float:
    """
    Compute the AUROC and plot the ROC curve of a Random Forest classifier distinguishing real from fake cells.

    Parameters
    ----------
    real_cells : np.ndarray
        A NumPy array representing real cell data (cells x features).
    fake_cells : np.ndarray
        A NumPy array representing fake/generated cell data (cells x features).
    output_dir : str
        Path to the directory where the ROC curve plot will be saved. The plot is saved as 'RF.png'.
    n_components : int, optional
        Number of principal components to retain during PCA, by default 50

    Returns
    -------
    float
        The area under the ROC curve (AUROC) for the classifier.
    """
    # create labels for real and fake data (real = 1, fake = 0)
    y_real = np.ones(real_cells.shape[0])
    y_fake = np.zeros(fake_cells.shape[0])

    # perform PCA
    pca = PCA(n_components=n_components)

    # split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        np.concatenate((real_cells, fake_cells), axis=0),
        np.hstack((y_real, y_fake)),
        test_size=0.3,
        shuffle=True,
    )

    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)

    # train and test RF
    rf = RandomForestClassifier(n_estimators=1000)
    rf.fit(X_train, y_train)
    preds = rf.predict_proba(X_test)
    fpr, tpr, _ = metrics.roc_curve(y_test, preds[:, 1])
    roc_auc = metrics.roc_auc_score(y_test, preds[:, 1])
    if plot:
        print('plotting ROC curve...')
        # plot ROC
        plt.figure(figsize=(5, 5))
        plt.title("Receiver Operating Characteristic")
        plt.plot(fpr, tpr, "b", label="AUC = %0.2f" % roc_auc)
        plt.legend(loc="lower right")
        plt.plot([0, 1], [0, 1], "r--")
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        plt.ylabel("True Positive Rate")
        plt.xlabel("False Positive Rate")
        #plt.savefig(output_dir + "RF.png", format="png", bbox_inches="tight")
        #print("RF ROC plot saved to", output_dir + "RF.png")

    return (roc_auc, fpr, tpr)


def evaluate(real_cells, fake_cells, plot=False) -> None:
    """
    Assess the data quality of the simulated dataset.

    - T-SNE plots of real vs simulated cells (jointly embedded and plotted).
    - Euclidean and Cosine distances between the centroids of real cells and simulated cells.
        The centroid cell was obtained by calculating the mean along the gene axis (across all simulated or real cells).
    - Area under the receiver operating characteristic curve of a random forest in distinguishing real cells from simulated ones.
        We perform dimensionality reduction using PCA to extract the top 50 PCs of each cell as the input features to the RF model.
        The RF model is composed of 1000 trees and the Gini impurity was used to measure the quality of a split.
    - Maximum mean discrepancy (MMD) to estimate the proximity of high-dimensional distributions of real and simulated cells without
      creating centroids.
    - Mean integration local inverse Simpson's Index (miLISI).
        iLISI captures the effective number of datatypes (real or simulated) to which datapoints of its local neighborhood belong.

    As a “control” (and to enable calibration of these scores), we also calculated these metrics using two halves of the reference test set.

    Parameters
    ----------
    cfg : ConfigParser
        Parser for config file containing program params.
    """
    
    if sparse.issparse(real_cells):
        real_cells = real_cells.todense()

    # Split the test set into 2 to compute the control metrics
    #num_rows = real_cells.shape[0]
    #half = num_rows // 2
    #real_cells_ctr1 = real_cells[:half, :]
    #real_cells_ctr2 = real_cells[half:, :]

    #tsne_real, tsne_generated = plot_tSNE(
     #       real_cells, fake_cells, output_dir
     #   )
 
    euclidean, cosine = compute_distances(real_cells, fake_cells)
    #euclidean_ctr, cosine_ctr = compute_distances(real_cells_ctr1, real_cells_ctr2)

    # print()
    # print("Euclidean distance (real vs fake):", euclidean)
    # print("Euclidean distance (control):", euclidean_ctr)


    # print()
    # print("Cosine distance (real vs fake):", cosine)
    # print("Cosine distance (control):", cosine_ctr)

    # print()
    rf_auroc, fpr, tpr = compute_RF_AUROC(
        real_cells, fake_cells, output_dir, plot=plot
    )
    #print("RF AUROC:", rf_auroc)
    return euclidean, cosine, rf_auroc, fpr, tpr

    # if cfg.getboolean("Evaluation", "compute miLISI"):
    #     print()
    #     tsne_real_ctr1, tsne_real_ctr2 = plot_tSNE(real_cells_ctr1, real_cells_ctr2, "")

    #     tsne_coords = np.vstack((tsne_real, tsne_generated))
    #     tsne_coords_ctr = np.vstack((tsne_real_ctr1, tsne_real_ctr2))

    #     metadata = pd.DataFrame(
    #         ["real"] * real_cells.shape[0] + ["generated"] * fake_cells.shape[0],
    #         columns=["type"],
    #     )
    #     metadata_ctr = pd.DataFrame(
    #         ["ctr1"] * tsne_real_ctr1.shape[0] + ["ctr2"] * tsne_real_ctr2.shape[0],
    #         columns=["type"],
    #     )

    #     lisis = compute_lisi(tsne_coords, metadata, ["type"])
    #     lisis_ctr = compute_lisi(tsne_coords_ctr, metadata_ctr, ["type"])
    #     print("miLISI (real vs fake):", np.mean(lisis))
    #     print("miLISI (control):", np.mean(lisis_ctr))
    
def plot_gene_TS_monkey(data, cell_type_list, gene_list, gene_name):
    gene_id = np.where(gene_list ==gene_name)[0][0] #trouver le gene ID
    data_ESC = data[cell_type_list=='ESC']
    data_d10 = data[cell_type_list=='d10']
    data_d20 = data[cell_type_list=='d20']
    data_d40 = data[cell_type_list=='d40']
    data_d60 = data[cell_type_list=='d60']
    data_d80 = data[cell_type_list=='d80']
    avg_exp = np.zeros(6)
    std_exp = np.zeros(6)
    avg_exp[0] = np.average(data_ESC[:,gene_id])
    std_exp[0] = np.std(data_ESC[:, gene_id])
    avg_exp[1] = np.average(data_d10[:,gene_id])
    std_exp[1] = np.std(data_d10[:, gene_id])
    avg_exp[2] = np.average(data_d20[:,gene_id])
    std_exp[2] = np.std(data_d20[:, gene_id])
    avg_exp[3] = np.average(data_d40[:,gene_id])
    std_exp[3] = np.std(data_d40[:, gene_id])
    avg_exp[4] = np.average(data_d60[:,gene_id])
    std_exp[4] = np.std(data_d60[:, gene_id])
    avg_exp[5] = np.average(data_d80[:,gene_id])
    std_exp[5] = np.std(data_d80[:, gene_id])
    X = [0, 1, 2, 4, 6, 8]
    return (X, avg_exp, std_exp)
    #return plt.errorbar(X, avg_exp, std_exp/3)

def plot_gene_TS_mouse(data, cell_type_list, gene_list, gene_name):
    gene_id = np.where(gene_list ==gene_name)[0][0] #trouver le gene ID
    data_EpiLC = data[cell_type_list=='EpiLC']
    data_d20 = data[cell_type_list=='d20']
    data_d40 = data[cell_type_list=='d40']
    data_d60 = data[cell_type_list=='d60']
    avg_exp = np.zeros(4)
    std_exp = np.zeros(4)
    avg_exp[0] = np.average(data_EpiLC[:,gene_id])
    std_exp[0] = np.std(data_EpiLC[:, gene_id])
    avg_exp[1] = np.average(data_d20[:,gene_id])
    std_exp[1] = np.std(data_d20[:, gene_id])
    avg_exp[2] = np.average(data_d40[:,gene_id])
    std_exp[2] = np.std(data_d40[:, gene_id])
    avg_exp[3] = np.average(data_d60[:,gene_id])
    std_exp[3] = np.std(data_d60[:, gene_id])
    X = [0, 2, 4, 6]
    return X, avg_exp, std_exp
    #return plt.errorbar(X, avg_exp, std_exp/3)

def plot_gene_TS_bulk(gene_name, species, bulk_table): #A completer quand j'aurai plus d'animaux
    values = bulk_table[bulk_table['gene']==gene_name]     
    if species =="macaque":
         X = [0, 2, 4, 6, 8]
         bulk_exp = np.zeros(5)
         bulk_exp[0] = (np.log(1+values['Mf_ESC1'])+np.log(1+values['Mf_ESC2']))/2
         bulk_exp[1] = (np.log(1+values['Mf_d2PGCLC1'])+np.log(1+values['Mf_d2PGCLC2']))/2
         bulk_exp[2] = (np.log(1+values['Mf_d4PGCLC1'])+np.log(1+values['Mf_d4PGCLC2']))/2
         bulk_exp[3] = (np.log(1+values['Mf_d6PGCLC1'])+np.log(1+values['Mf_d6PGCLC2']))/2
         bulk_exp[4] = (np.log(1+values['Mf_d8PGCLC1'])+np.log(1+values['Mf_d8PGCLC2']))/2
     
    if species =="mouse":
        X = [-1, 0, 2, 4, 6]
        bulk_exp = np.zeros(5)
        bulk_exp[0] = (np.log(1+values['mESC#1'])+np.log(1+values['mESC#2']))/2
        bulk_exp[1] = (np.log(1+values['EpiLC#1'])+np.log(1+values['EpiLC#2']))/2
        bulk_exp[2] = (np.log(1+values['d2BV+#1'])+np.log(1+values['d2BV+#2']))/2
        bulk_exp[3] = (np.log(1+values['d4BVSC+#1'])+np.log(1+values['d4BVSC+#2']))/2
        bulk_exp[4] = (np.log(1+values['d6BVSC+#1'])+np.log(1+values['d6BVSC+#2']))/2
    return X, bulk_exp
#%%
