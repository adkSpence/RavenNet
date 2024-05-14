import re
import codecs
from scipy.sparse import csr_matrix


def tokenize(text):
    return re.findall(r'\b\w\w+\b', text.lower())


def tokenize_doc(documents):

    with codecs.open(documents, encoding='latin1') as doc:

        doc = doc.read().lower()
        _header, _blankline, body = doc.partition('\n\n')

        return tokenize(body)


def build_vocabulary(documents, min_occurrence=3):

    # Changing implementation to account for memory efficiency: Filter based on Frequency
    word_count = {}
    for doc in documents:
        words = tokenize(doc)
        for word in words:
            if word in word_count:
                word_count[word] += 1
            else:
                word_count[word] = 1

    # Filter words to remove those that occur less than the min_occurrence threshold
    vocabulary = [word for word, count in word_count.items() if count >= min_occurrence]

    return sorted(vocabulary)


def vectorize(document, vocabulary):
    word_index = {word: idx for idx, word in enumerate(vocabulary)}
    rows, cols, data = [], [], []
    words = tokenize(document)
    for word in words:
        if word in word_index:
            idx = word_index[word]
            rows.append(0)  # Process one doc at a time
            cols.append(idx)
            data.append(1)  # Use 1 here to increment the count later in csr_matrix creation

    # Create a sparse matrix for the document
    return csr_matrix((data, (rows, cols)), shape=(1, len(vocabulary)), dtype=int)


def build_doc_term_matrix(documents, vocabulary):
    rows, cols, data = [], [], []
    for idx, doc in enumerate(documents):
        doc_vector = vectorize(doc, vocabulary)
        # Append data from the document vector to the lists
        rows.extend([idx] * len(doc_vector.data))
        cols.extend(doc_vector.indices)
        data.extend(doc_vector.data)

    # Create a full sparse matrix for all documents
    return csr_matrix((data, (rows, cols)), shape=(len(documents), len(vocabulary)), dtype=int)
