import matplotlib.pyplot as plt
import seaborn as sns




def plot_numerical_distribution(data, feature):

    plt.figure(figsize=(10, 5))

    sns.histplot(data=data, x=feature, bins=30, kde=True)

    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Frequency')

    plt.tight_layout()
    plt.show()


def plot_categorical_distribution(data, feature):

    plt.figure(figsize=(8, 5))

    sns.countplot(data=data, x=feature)

    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Count')

    plt.tight_layout()
    plt.show()


def plot_domain_distribution(data, feature='domain'):

    top_domains = data[feature].value_counts().head(15)

    plt.figure(figsize=(10, 6))

    sns.barplot(x=top_domains.values, y=top_domains.index)

    plt.title('Top 15 Most Frequent Domains')
    plt.xlabel('Count')
    plt.ylabel('Domain')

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