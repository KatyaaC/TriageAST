import pickle


def unsafe_restore(blob: bytes):
    # Dead code: imported by main.py but never called.
    return pickle.loads(blob)
