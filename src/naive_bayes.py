from collections import defaultdict

import numpy as np

from src.base import BaseClassifier


class MultinomialNaiveBayes(BaseClassifier):
    """
     Multinomial Naive Bayes


     :param data_info       : dict
                            0: data label/ y (exptected value)
                            doc_count : number of document that belongs to label 0
                            tokens_count : number of tokens the belongs to label 0
                            tokens : all the tokens and their number of occurences in the label 0

                                Eg:. { 0: {'doc_count' : 480,
                                        'tokens_count' : 14552
                                        'tokens' : {'date' : 33, 'from' : 23}
                                        }
                                    }
     :param total_document_count: int
                            Total number of documents in the whole datasets
     :param vocabulary      : dict
                            dictionary of all the vocab present in the datasets including their number of occurences

                                Eg:. {'date' : 20, 'from' : 23}

     :param priors          : dict
                            {'0' : 0.235, '1' : 0.568}
                            0 : category/lass
                            0.235 : prior probability value

                            Prior probability for each class/category/label

                                Eg:. log(p(c=0)) = log(number of items in c = 0) - log(total items in whole datasets)
                                log(p(c=11)) = log(480) - log(11314)

     :param conditionals    : dict
                            {0 : {'date': 0.356,
                                'from' : 0.557}
                            }
                            Conditional probability of each term in input datasets

                                Eg:. conditional probability of a term = log(term count in particular class) - log(token size in a class + size of vocabulary)
                                p(A/B) = p(A intersection B) / p(B)

     :param alpha           : float, Laplace smoothing parameter (default=1.0)
     """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.priors = {}
        self.conditionals = {}

    def fit(self, input_feats, target_vals):
        """

                Parameters
                 -----------
                 :param input_feats              : np array
                                        input training points, size N:D
                 :param target_vals               : np array
                                        target/expected values

                Returns: Prior and Conditional probabilities

                """

        # Number of documents
        n_docs = input_feats.shape[0]  # Use shape[0] to get the number of rows (documents)

        # Vocabulary size
        vocabulary_size = input_feats.shape[1]  # Use shape[1] to get the number of columns (terms)

        # Calculate class priors
        label_counts = np.bincount(target_vals)
        self.priors = {label: np.log(count / n_docs) for label, count in enumerate(label_counts) if count > 0}

        # Calculate term frequencies and conditional probabilities
        self.conditionals = {}
        for label in np.unique(target_vals):
            # Create a submatrix for documents of this class
            class_submatrix = input_feats[target_vals == label]

            # Sum term frequencies across all documents of this class
            term_frequencies = class_submatrix.sum(axis=0)
            term_frequencies = np.squeeze(
                np.asarray(term_frequencies))  # Convert from sparse matrix format to a dense array

            # Smoothed counts
            smoothed_term_freq = term_frequencies + self.alpha

            # Total counts including smoothing
            total_smoothed_terms = np.sum(smoothed_term_freq) + self.alpha * vocabulary_size

            # Log probabilities of terms given the class
            self.conditionals[label] = np.log(smoothed_term_freq) - np.log(total_smoothed_terms)

    def predict(self, _input_feats):
        # Log probability of each class
        log_probs = np.array(
            [self.priors[class_label] + _input_feats.dot(self.conditionals[class_label].T) for class_label in self.priors])
        # Return the class with the highest probability
        return np.argmax(log_probs, axis=0)



