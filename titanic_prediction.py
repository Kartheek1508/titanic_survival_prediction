import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

test_ids = test_df["PassengerId"]
test_df["Survived"] = None

df = pd.concat([train_df, test_df], axis=0)


df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

df["FareBin"] = pd.qcut(df["Fare"], 4, labels=False)


df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

df["Surname"] = df["Name"].str.split(",").str[0]
df["FamilyGroup"] = df.groupby("Surname")["Surname"].transform("count")
df["FamilyGroup"] = df["FamilyGroup"].apply(
    lambda x: 1 if x == 1 else (2 if x <= 4 else 3)
)

df["Title"] = df["Name"].str.split(",").str[1].str.split(".").str[0].str.strip()

df["Title"] = df["Title"].replace([
    "Lady", "Countess", "Capt", "Col", "Don", "Dr",
    "Major", "Rev", "Sir", "Jonkheer", "Dona"
], "Rare")

df["Title"] = df["Title"].replace({
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs"
})

df["Title_Pclass"] = df["Title"] + "_" + df["Pclass"].astype(str)


df["Age"] = df.groupby("Title")["Age"].transform(
    lambda x: x.fillna(x.median())
)
df["Age"] = df["Age"].fillna(df["Age"].median())

df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)
df = pd.get_dummies(df, columns=["Title"], drop_first=True)
df = pd.get_dummies(df, columns=["Title_Pclass"], drop_first=True)

df = df.drop(columns=[
    "Name",
    "Cabin",
    "SibSp",
    "Parch",
    "Surname"
])


df["TicketGroup"] = df.groupby("Ticket")["Ticket"].transform("count")
df["TicketGroup"] = df["TicketGroup"].apply(
    lambda x: 1 if x == 1 else (2 if x <= 4 else 3)
)
df = df.drop(columns=["Ticket"])


train_processed = df[df["Survived"].notnull()]
test_processed = df[df["Survived"].isnull()]

X = train_processed.drop("Survived", axis=1)
y = train_processed["Survived"].astype(int)

X_test_final = test_processed.drop("Survived", axis=1)


model = LogisticRegression(max_iter=3000)

model.fit(X, y)

preds = model.predict(X_test_final)


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(model, X, y, cv=cv)

print("Fold scores:", scores)
print("Mean accuracy:", scores.mean())
print("Std deviation:", scores.std())