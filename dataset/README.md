# arXiv abstract dataset

We used the [arXiv metadata dataset](https://arxiv.org/abs/1905.00075) as the source of our experimental corpus. This dataset contains metadata for over one million academic papers submitted to arXiv over the past three decades, including titles, authors, abstracts, and subject categories, and is both rich in content and high in quality. We selected abstracts from six major domains—*Computer Science (CS), Electrical Engineering and Systems Science (EESS), Mathematics, Physics, Quantitative Biology (QB), and Statistics*—as representative samples across diverse domains.

## Download and preparation

1. Download the raw dataset from [Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv) and place the data file in the current directory.
2. Run [data_classify.ipynb](data_classify.ipynb) from the current directory. It keeps abstracts with 100–500 words for which all category labels belong to a single domain. It saves one CSV file per domain in `classified/` and records the number of abstracts per domain in `classified/category_counts.csv`.
3. Next, run [data_split.ipynb](data_split.ipynb). It randomly selects 14,000 abstracts per domain: 10,000 for training, 2,000 for validation, and 2,000 for test. It saves each domain’s full sample, its three splits, and their word-count summaries in `split/`.

## Dataset used in our work

For convenience, we provide the dataset used in our work in [`split/`](split/). We prepared it from [Kaggle dataset version 255](https://www.kaggle.com/datasets/Cornell-University/arxiv/versions/255). You can use it directly without running the notebooks.

The table below shows the word count statistics for all samples in each domain, as reported in [`analyse_sample.csv`](split/analyse_sample.csv).

| Domain | Min | Max | Mean |
| --- | ---: | ---: | ---: |
| CS | 100 | 470 | 178.36 |
| EESS | 100 | 446 | 175.75 |
| Mathematics | 100 | 484 | 148.45 |
| Physics | 100 | 453 | 171.84 |
| QB | 100 | 397 | 188.93 |
| Statistics | 100 | 492 | 176.39 |
