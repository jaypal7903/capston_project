import pickle
import os

# Define the path to the .pkl file
pkl_file_path = '../models/vectorizer.pkl'

# Check if file exists
if os.path.exists(pkl_file_path) :
    print(f"File Found: {pkl_file_path}")
    try:
        # Attempt to the load file
        vectorizer = pickle.load(open(pkl_file_path, 'rb'))
        print('File loaded sucessfully.')
    except Exception as e:
        # Handle exception during file loading
        print(f"Error loading .pkl file: {e}")
else:
    print(f"File not found: {pkl_file_path}. please check the path and try again.")