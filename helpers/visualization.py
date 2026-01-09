import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, roc_curve, auc


def plot_class_distribution(y: pd.Series, title: str = "Class Distribution"):
    """Plots the distribution of the target variable."""
    plt.figure(figsize=(6, 4))
    sns.countplot(x=y)
    plt.title(title)
    plt.show()


def plot_correlation_heatmap(data: pd.DataFrame, title: str = "Correlation Heatmap"):
    """Plots a correlation heatmap for the dataframe."""
    plt.figure(figsize=(12, 10))
    sns.heatmap(data.corr(), annot=False, cmap="coolwarm")
    plt.title(title)
    plt.show()


def plot_pca(X: pd.DataFrame, n_components: int = 2, title: str = "PCA Visualization"):
    """Plots 2D dimensionality reduction using PCA."""
    pca = PCA(n_components=n_components)
    components = pca.fit_transform(X)

    plt.figure(figsize=(8, 6))
    plt.scatter(components[:, 0], components[:, 1], alpha=0.5)
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()


def plot_tsne_clustering(X: pd.DataFrame, n_clusters: int = 2, random_state: int = 42):
    """
    Performs KMeans clustering and visualizes results using t-SNE.
    """
    # Clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    clusters = kmeans.fit_predict(X)

    # t-SNE
    tsne = TSNE(n_components=2, random_state=random_state)
    X_embedded = tsne.fit_transform(X)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        X_embedded[:, 0], X_embedded[:, 1], c=clusters, cmap="viridis", alpha=0.6
    )
    plt.title("t-SNE Visualization with KMeans Clusters")
    plt.colorbar(scatter, label="Cluster")
    plt.show()


def plot_confusion_matrix_heatmap(y_true, y_pred, title: str = "Confusion Matrix"):
    """Plots a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.show()


def plot_roc_curve_viz(y_true, y_proba, title: str = "ROC Curve"):
    """Plots the ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})"
    )
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.show()


def plot_feature_importance(
    model, feature_names, top_n: int = 20, title: str = "Feature Importance"
):
    """
    Plots feature importance for tree-based models.

    Args:
        model: A trained model with feature_importances_ attribute
        feature_names: List of feature names
        top_n: Number of top features to display
        title: Plot title
    """
    if not hasattr(model, "feature_importances_"):
        print("Model does not have feature_importances_ attribute.")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    plt.figure(figsize=(10, 8))
    plt.title(title)
    plt.barh(range(top_n), importances[indices][::-1], align="center")
    plt.yticks(range(top_n), [feature_names[i] for i in indices][::-1])
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.show()


def plot_shap_summary(
    model, X, feature_names=None, plot_type: str = "bar", title: str = "SHAP Summary"
):
    """
    Plots SHAP summary for model explainability.

    Args:
        model: A trained model
        X: Feature data (DataFrame or array)
        feature_names: Optional list of feature names
        plot_type: "bar" for bar chart, "dot" for beeswarm plot
        title: Plot title
    """
    try:
        import shap
    except ImportError:
        print("SHAP is not installed. Install with: pip install shap")
        return

    # Create explainer based on model type
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
    except Exception:
        try:
            explainer = shap.Explainer(model, X)
            shap_values = explainer(X).values
        except Exception as e:
            print(f"Could not create SHAP explainer: {e}")
            return

    # Handle multi-class output
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Use positive class for binary classification

    print(title)
    plt.figure()
    if plot_type == "bar":
        shap.summary_plot(
            shap_values, X, feature_names=feature_names, plot_type="bar", show=False
        )
    else:
        shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.title(title)
    plt.tight_layout()
    plt.show()
