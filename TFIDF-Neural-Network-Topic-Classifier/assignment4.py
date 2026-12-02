"""
COMP 3106 Assignment 4
Names:
  Mohamed Azab    (101331588)
  Yassin Koubeisy (101352113)
"""

import math
import os


# order of the neurons and of the returned scores
TOPICS = ['business', 'entertainment', 'politics']


# reads a document into a list of words
def read_words(filepath):
  with open(filepath, encoding = 'utf-8-sig') as f:
    return f.read().split()


# weighted sum of the inputs
def dot(weights, x):
  return sum(w * xj for w, xj in zip(weights, x))


# softmax, max subtracted to avoid overflow
def softmax(z):
  max_z = max(z)
  exps = [math.exp(zi - max_z) for zi in z]
  total = sum(exps)
  return [e / total for e in exps]


class bag_of_words_model:

  def __init__(self, directory):
    # directory is the full path to a directory containing documents for training

    # read all training documents
    docs = []
    for filename in sorted(os.listdir(directory)):
      path = os.path.join(directory, filename)
      if os.path.isfile(path) and filename.lower().endswith('.txt'):
        docs.append(read_words(path))

    # vocabulary in alphabetical order and word -> index map
    self.vocabulary = sorted({word for words in docs for word in words})
    self.index = {word: i for i, word in enumerate(self.vocabulary)}

    # document frequency of each word
    df = [0] * len(self.vocabulary)
    for words in docs:
      for word in set(words):
        df[self.index[word]] += 1

    # idf = log base 2 of (N / df), stored for tf_idf and predict
    num_docs = len(docs)
    self.idf = [math.log2(num_docs / count) for count in df]

  def tf_idf(self, document_filepath):
    # document_filepath is the full file path to a test document

    # uses the vocabulary and idf learned in the constructor
    words = read_words(document_filepath)
    if not words:
      return [0.0] * len(self.vocabulary)

    # word counts, words not in vocabulary ignored
    counts = [0] * len(self.vocabulary)
    for word in words:
      if word in self.index:
        counts[self.index[word]] += 1

    # tf = count / total words in document
    total = len(words)
    tf_idf_vector = [(c / total) * idf for c, idf in zip(counts, self.idf)]

    # Return the term frequency-inverse document frequency vector for the document
    return tf_idf_vector

  def predict(self, document_filepath, business_weights, entertainment_weights, politics_weights):
    # document_filepath is the full file path to a test document
    # business_weights is a list of weights for the business artificial neuron
    # entertainment_weights is a list of weights for the entertainment artificial neuron
    # politics_weights is a list of weights for the politics artificial neuron

    x = self.tf_idf(document_filepath)

    # one layer of three neurons: z_i = sum_j w_ij * x_j (no bias), softmax activation
    z = [dot(w, x) for w in (business_weights, entertainment_weights, politics_weights)]
    scores = softmax(z)

    # predicted topic is the neuron with the highest score
    best = scores.index(max(scores))
    predicted_label = TOPICS[best]

    # Return the predicted label from the neural network model
    # Return the score from each neuron
    return predicted_label, scores
