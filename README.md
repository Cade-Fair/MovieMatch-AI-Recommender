# MovieMatch: Personalized Movie Recommendations Through Relational Neural Learning

MovieMatch is an AI-powered movie recommendation prototype designed to provide personalized movie recommendations based on user preferences.

The system uses the MovieLens 20M dataset and compares a traditional Matrix Factorization baseline with a deep-learning recommendation approach based on LightGCN.

## Project Goal

Streaming platforms contain thousands of movies, which can make it difficult for users to decide what to watch. MovieMatch explores whether user-rating interactions can be used to learn personalized preferences and generate a small set of relevant movie recommendations.

The final prototype produces a ranked Top-3 movie recommendation for a user.

## Dataset

This project uses the MovieLens 20M dataset from GroupLens.

Dataset characteristics:

- Approximately 20 million ratings
- Approximately 138,000 users
- Approximately 27,000 movies
- Ratings from 0.5 to 5.0
- Movie metadata including titles and genres

The dataset is downloaded by the notebook and is not stored directly in this repository.

Dataset source:
https://grouplens.org/datasets/movielens/20m/

## Models

### Matrix Factorization

Matrix Factorization is used as the collaborative-filtering baseline. User and movie embeddings are learned from explicit rating data.

The baseline is evaluated using:

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)

### LightGCN

LightGCN is used as the project's deep recommendation model.

A user-movie interaction graph is constructed using positive interactions, defined as ratings greater than or equal to 4.0. LightGCN learns user and movie embeddings through graph propagation.

The model is trained using Bayesian Personalized Ranking (BPR) loss.

Recommendation performance is evaluated using:

- Recall@3
- NDCG@3

## Data Preprocessing

To make training computationally feasible in Google Colab:

1. Users and movies with insufficient interaction history are filtered.
2. A reproducible sample of the MovieLens ratings is selected using a fixed random seed.
3. User and movie IDs are mapped to continuous embedding indices.
4. Interactions are ordered chronologically.
5. For eligible users, the final interaction is assigned to the test set and the second-to-last interaction to validation.
6. Remaining interactions are used for training.
7. Ratings greater than or equal to 4.0 are treated as positive interactions for LightGCN.

A fixed random seed of 42 is used to improve reproducibility.

## Final Results

Matrix Factorization achieved:

- RMSE: 0.9290
- MAE: 0.7253

LightGCN achieved:

- Recall@3: 0.0020
- NDCG@3: 0.001631

The relatively low Top-3 ranking scores demonstrate the difficulty of retrieving a held-out relevant movie from a large candidate set using a lightweight model trained on a computationally restricted subset.

## Example Recommendations

For one example MovieLens user, MovieMatch generated the following Top-3 recommendations:

1. A Fish Called Wanda (1988)
2. Alien (1979)
3. Unforgiven (1992)

## Running the Project

The project was developed and tested using Google Colab.

1. Download `MovieMatch_Final.ipynb`.
2. Upload the notebook to Google Colab.
3. Run the notebook cells.
4. The notebook loads the MovieLens dataset, preprocesses the data, trains the models, evaluates performance, and generates recommendations.

## Dependencies

The primary Python packages are:

- pandas
- numpy
- matplotlib
- scikit-learn
- torch

## Outputs

The final pipeline produces:

- MovieMatch_Final_Results.csv
- MovieMatch_Example_Recommendations.csv
- mf_training_curve.png
- lightgcn_training_curve.png
- lightgcn_metrics.png

## Limitations and Future Work

Current limitations include dataset sparsity, popularity imbalance, limited training time, random negative sampling, and cold-start users.

Potential future improvements include genre integration, improved negative sampling, hyperparameter optimization, training on a larger portion of MovieLens 20M, additional graph relationships, and improved cold-start handling.

## Team

CS 450 Term Project - Fall 2026

- Samuel Gotama - Data & Analysis
- Dee Edwards - Model Development
- Aloys Lalaque - Evaluation & Integration
- Aditya Jasti - Research & Documentation
- Cade Fair - Prototype & Interface Development
