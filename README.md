# IMDB Sentiment Analysis with Simple RNN

A deep learning project that uses a Simple Recurrent Neural Network (RNN) to classify movie reviews from the IMDB dataset as positive or negative.

## Project Overview

This project implements a sentiment analysis model using TensorFlow/Keras to predict whether movie reviews are positive or negative. The model uses a Simple RNN architecture with word embeddings to process sequential text data.

## Dataset

- **Source**: IMDB Movie Reviews Dataset (via Keras)
- **Size**: 50,000 movie reviews
- **Classes**: Binary (Positive/Negative)
- **Vocabulary**: Top 10,000 most frequent words
- **Split**: 80% training, 20% testing

## Model Architecture

```
Model: Sequential
_________________________________________________________________
Layer (type)                 Output Shape              Params
=================================================================
Embedding                    (None, None, 128)         1,280,000
SimpleRNN                    (None, 128)               32,896
Dense                        (None, 1)                 129
=================================================================
```

### Key Components:
- **Embedding Layer**: Converts word indices to 128-dimensional vectors (10,000 vocabulary size)
- **SimpleRNN Layer**: 128 units with tanh activation for sequence processing
- **Dense Layer**: Single output neuron with sigmoid activation for binary classification

## Features

- Word embedding representation
- Sequence padding to uniform length (200 words)
- Early stopping to prevent overfitting
- Training/validation accuracy and loss visualization
- Model persistence (saved as `.h5` file)
- Individual review prediction capability

## Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

### Dependencies:
- tensorflow==2.15.0
- numpy
- matplotlib
- keras
- pandas
- scikit-learn
- tensorboard
- streamlit

## Installation & Setup

1. Clone or download this repository
2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
   Or run the training script directly:
   ```bash
   python RNNProject.py
   ```

## Usage

### Option 1: Streamlit Web App (Recommended)

Run the interactive web application:

```bash
streamlit run app.py
```

The Streamlit app provides:
- **Home Page**: Project overview and information
- **Train Model**: Interactive model training with customizable hyperparameters
- **Predict Sentiment**: Real-time sentiment analysis for custom movie reviews

Features:
- Visual training progress and metrics
- Interactive prediction interface
- Sample reviews to test
- Real-time confidence scores

### Option 2: Command Line Training

```bash
python RNNProject.py
```

The script will:
1. Load and preprocess the IMDB dataset
2. Train the RNN model with early stopping
3. Generate accuracy and loss plots
4. Save the trained model as `Simple_rnn_imdb_model.h5`
5. Evaluate on test data
6. Make sample predictions

### Making Predictions

The model predicts sentiment scores between 0 and 1:
- **Score > 0.5**: Positive sentiment
- **Score ≤ 0.5**: Negative sentiment

## Results

The model is trained with:
- **Optimizer**: Adam
- **Loss Function**: Binary Crossentropy
- **Metrics**: Accuracy
- **Epochs**: Up to 20 (with early stopping)
- **Batch Size**: 32
- **Validation Split**: 20%

Performance metrics are displayed after training, including test loss and test accuracy.

## Visualizations

The project generates two plots:
1. **Training vs Validation Accuracy** (`Figure_1.png`)
2. **Training vs Validation Loss** (`Figure_2.png`)

These visualizations help monitor model performance and detect overfitting.

## Project Structure

```
RNN/
│
├── app.py                    # Streamlit web application
├── RNNProject.py              # Main training script
├── requirements.txt           # Project dependencies
├── Simple_rnn_imdb_model.h5  # Saved trained model
├── Figure_1.png              # Accuracy plot
├── Figure_2.png              # Loss plot
└── README.md                 # Project documentation
```

## Model Workflow

1. **Data Loading**: Load IMDB dataset with 10,000 most frequent words
2. **Data Preprocessing**: Concatenate and resplit data (80-20)
3. **Sequence Padding**: Pad sequences to length 200
4. **Model Building**: Create Sequential model with Embedding, SimpleRNN, and Dense layers
5. **Training**: Train with early stopping callback
6. **Evaluation**: Assess performance on test set
7. **Prediction**: Classify individual reviews

## Key Hyperparameters

- `max_features`: 10,000 (vocabulary size)
- `max_len`: 200 (sequence length)
- `embedding_dim`: 128
- `rnn_units`: 128
- `epochs`: 20 (max)
- `batch_size`: 32
- `early_stopping_patience`: 5

## Future Improvements

- Experiment with LSTM/GRU layers for better performance
- Add dropout layers to reduce overfitting
- Implement bidirectional RNN
- Try different embedding dimensions
- Add more dense layers
- Experiment with different optimizers and learning rates

## License

This project is for educational purposes.

## Author

Kousik Maity

## Acknowledgments

- IMDB Dataset provided by Keras
- TensorFlow/Keras framework
