import re
import codecs
from scipy.sparse import csr_matrix, vstack
import os


def tokenize(text):
    return re.findall(r'\b\w\w+\b', text.lower())


def tokenize_doc(documents):

    with codecs.open(documents, encoding='latin1') as doc:

        doc = doc.read().lower()
        _header, _blankline, body = doc.partition('\n\n')

        return tokenize(body)


def build_vocabulary(documents):
    vocabulary = set()

    for doc in documents:
        # Check if the document is a path to a file
        if os.path.isfile(doc):

            with open(doc, 'r', encoding='latin1') as file:
                text = file.read()

        else:
            text = doc

        words = tokenize(text)
        vocabulary.update(words)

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


def read_batch_docs(documents, batch_size=100):
    """Generator function to read documents in batches from a directory"""
    for i in range(0, len(documents), batch_size):
        yield documents[i:i + batch_size]


def build_dtm_incremental(doc_batches, vocabulary):
    vocab_idx = {word: i for i, word in enumerate(vocabulary)}
    dtm = csr_matrix((0, len(vocabulary)))

    for batch in doc_batches:
        batch_rows, batch_cols, batch_data = [], [], []

        for doc_idx, doc in enumerate(batch):
            words = tokenize(doc)

            for word in words:
                if word in vocab_idx:
                    batch_rows.append(doc_idx)
                    batch_cols.append(vocab_idx[word])
                    batch_data.append(1)

        batch_dtm = csr_matrix((batch_data, (batch_rows, batch_cols)), shape=(len(batch), len(vocabulary)))

        dtm = vstack([dtm, batch_dtm])

    return dtm


def build_complete_dtm(docs, vocabulary):
    doc_batches = read_batch_docs(docs)
    dtm = csr_matrix((0, len(vocabulary)))

    for batch in doc_batches:
        batch_dtm = build_dtm_incremental([batch], vocabulary)
        dtm = vstack([dtm, batch_dtm])

    return dtm


def create_label_encoder(labels):
    """ Create a dictionary that maps each unique label to an integer. """
    label_to_int = {label: idx for idx, label in enumerate(set(labels))}
    return label_to_int


def encode_labels(labels, encoder):
    """ Convert a list of labels to integers using the provided encoder. """
    return [encoder[label] for label in labels]