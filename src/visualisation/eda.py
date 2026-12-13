import matplotlib.pyplot as plt
import seaborn as sns


def plot_feature_distribution(data, feature):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        x=feature,
        data=data
    )

    plt.title(f'Distribution of {feature}')
    plt.tight_layout()
    plt.show()


def plot_correlation(data):

    # Only numerical features
    numeric_data = data.select_dtypes(
        include='number'
    )

    plt.figure(figsize=(15, 12))

    sns.heatmap(
        numeric_data.corr(),
        annot=True,
        cmap='coolwarm',
        linewidths=0.5
    )

    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.show()


def plot_class_distribution(data):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        x='Category',
        data=data
    )

    plt.title('URL Category Distribution')
    plt.xlabel('Category')
    plt.ylabel('Count')

    plt.tight_layout()
    plt.show()