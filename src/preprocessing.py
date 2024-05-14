import re
import codecs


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
    word_counts = {word: 0 for word in vocabulary}
    words = tokenize(document)

    for word in words:
        if word in word_counts:
            word_counts[word] += 1

    return [word_counts[word] for word in vocabulary]


def build_doc_term_matrix(documents, vocabulary):
    return [vectorize(doc, vocabulary) for doc in documents]