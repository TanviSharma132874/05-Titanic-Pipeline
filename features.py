"""Feature engineering, shared by training and the app so both do the same thing."""

NUMERIC = ["age", "fare", "sibsp", "parch", "family_size", "is_alone", "is_child", "fare_per_person"]
CATEGORICAL = ["pclass", "sex", "embarked"]
RAW = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]


def add_features(df):
    df = df.copy()
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)
    df["is_child"] = (df["age"] < 16).astype(int)  # unknown age counts as not a child
    df["fare_per_person"] = df["fare"] / df["family_size"]
    return df
