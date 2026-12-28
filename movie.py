
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Create movie dataset
data = {
    'Movie': [
        'Avengers',
        'Iron Man',
        'Thor',
        'Titanic',
        'The Notebook',
        'Avatar',
        'Interstellar',
        'Inception',
        'Joker',
        'Batman'
    ],

    'Genre': [
        'Action Adventure',
        'Action Science Fiction',
        'Action Fantasy',
        'Romance Drama',
        'Romance Drama',
        'Science Fiction Adventure',
        'Science Fiction Drama',
        'Science Fiction Thriller',
        'Crime Drama',
        'Action Crime'
    ]
}

# Step 2: Convert data into DataFrame
df = pd.DataFrame(data)

# Step 3: Convert genres into numerical values
cv = CountVectorizer()

genre_matrix = cv.fit_transform(df['Genre'])

# Step 4: Calculate similarity between movies
similarity = cosine_similarity(genre_matrix)

# Step 5: Create recommendation function
def recommend_movie(movie_name):

    if movie_name not in df['Movie'].values:
        print("Movie not found!")
        return

    # Get movie index
    movie_index = df[df['Movie'] == movie_name].index[0]

    # Get similarity scores
    scores = list(enumerate(similarity[movie_index]))

    # Sort movies based on similarity
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # Display top 5 recommendations
    print("\nRecommended Movies:")

    count = 0

    for i in scores:
        if i[0] != movie_index:
            print(df.iloc[i[0]]['Movie'])
            count += 1

        if count == 5:
            break


# Step 6: Get user input
print("MOVIE RECOMMENDATION ENGINE")

movie = input("Enter your favourite movie: ")

recommend_movie(movie)
