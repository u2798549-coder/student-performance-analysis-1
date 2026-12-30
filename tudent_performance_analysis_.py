
!pip install pandas matplotlib scikit-learn

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

print("All Libraries Imported Successfully!")

# Part 1: Create Student Dataset

data = {
    'Student_ID': [101, 102, 103, 104, 105,
                   106, 107, 108, 109, 110,
                   111, 112, 113, 114, 115],

    'Student_Name': ['Ali', 'Ahmed', 'Usman', 'Hassan',
                     'Bilal', 'Hamza', 'Zain', 'Ayesha',
                     'Fatima', 'Sara', 'Umar', 'Hira',
                     'Danish', 'Noor', 'Asad'],

    'Attendance': [90, 85, 70, 95, 60,
                   80, 75, 92, 65, 88,
                   72, 96, 55, 82, 78],

    'Study_Hours': [5, 4, 2, 6, 1,
                    3, 4, 7, 2, 5,
                    3, 6, 1, 4, 3],

    'Assignment_Marks': [85, 80, 55, 90, 45,
                         70, 75, 95, 50, 88,
                         60, 92, 40, 78, 68],

    'Quiz_Marks': [80, 75, 50, 88, 40,
                   65, 70, 90, 45, 85,
                   55, 95, 35, 72, 60],

    'Final_Marks': [85, 78, 55, 92, 40,
                    70, 75, 95, 48, 88,
                    58, 96, 35, 80, 65]
}

# Create DataFrame
df = pd.DataFrame(data)

# Display Complete Dataset
print("Complete Student Dataset")
display(df)

# Display First Five Records
print("First Five Records")
display(df.head())

# Calculate Final Marks
print("Average Marks:", df['Final_Marks'].mean())
print("Highest Marks:", df['Final_Marks'].max())
print("Lowest Marks:", df['Final_Marks'].min())

# Dataset Information
print("Dataset Shape:", df.shape)
print("Column Names:", df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

# Graph 1: Line Chart

plt.figure(figsize=(10, 5))

plt.plot(df['Student_Name'],
         df['Final_Marks'],
         color='green',
         marker='o',
         linestyle='--',
         label='Final Marks')

plt.title('Students Final Marks')
plt.xlabel('Student Names')
plt.ylabel('Final Marks')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)

plt.show()

# Graph 2: Vertical Bar Chart

plt.figure(figsize=(10, 5))

bars = plt.bar(df['Student_Name'],
               df['Final_Marks'],
               color='skyblue',
               width=0.6)

plt.bar_label(bars)

plt.title('Comparison of Final Marks')
plt.xlabel('Student Names')
plt.ylabel('Final Marks')
plt.xticks(rotation=45)
plt.grid(axis='y')

plt.show()

# Graph 3: Horizontal Bar Chart

plt.figure(figsize=(10, 5))

plt.barh(df['Student_Name'],
         df['Attendance'],
         color='orange',
         label='Attendance')

plt.title('Students Attendance Percentage')
plt.xlabel('Attendance Percentage')
plt.ylabel('Student Names')
plt.legend()
plt.grid(axis='x')

plt.show()

# Graph 4: Scatter Plot

plt.figure(figsize=(8, 5))

plt.scatter(df['Study_Hours'],
            df['Final_Marks'],
            color='red',
            marker='o',
            s=100,
            label='Students')

plt.title('Study Hours vs Final Marks')
plt.xlabel('Study Hours')
plt.ylabel('Final Marks')
plt.legend()
plt.grid(True)

plt.show()

# Graph 5: Histogram

plt.figure(figsize=(8, 5))

plt.hist(df['Final_Marks'],
         bins=5,
         color='purple',
         edgecolor='black',
         label='Final Marks')

plt.title('Distribution of Final Marks')
plt.xlabel('Final Marks')
plt.ylabel('Number of Students')
plt.legend()
plt.grid(axis='y')

plt.show()

# Part 3: Data Interpretation

# Highest Marks
highest = df.loc[df['Final_Marks'].idxmax()]

print("Student with Highest Marks:")
print(highest[['Student_Name', 'Final_Marks']])

# Lowest Marks
lowest = df.loc[df['Final_Marks'].idxmin()]

print("\nStudent with Lowest Marks:")
print(lowest[['Student_Name', 'Final_Marks']])

# Attendance Below 75%
print("\nStudents with Attendance Below 75%:")

print(df[df['Attendance'] < 75][
    ['Student_Name', 'Attendance']
])

# Relationship between Study Hours and Final Marks
print("\nCorrelation:")
print(df['Study_Hours'].corr(df['Final_Marks']))

# Histogram Marks Ranges
print("\nHistogram Marks Ranges:")

print(pd.cut(df['Final_Marks'], bins=5).value_counts().sort_index())

# Part 4: Create Pass Column

df['Pass'] = (df['Final_Marks'] >= 60).astype(int)

print("Dataset with Pass Column:")
display(df)

# Select Input Features (X)

X = df[['Attendance',
        'Study_Hours',
        'Assignment_Marks',
        'Quiz_Marks']]

# Select Target Variable (y)

y = df['Pass']

# Display X and y

print("Input Features X:")
display(X)

print("Target Variable y:")
display(y)

print("Pass and Fail Count:")
print(df['Pass'].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Training target records:", len(y_train))
print("Testing target records:", len(y_test))

print("Training rows match:",
      len(X_train) == len(y_train))

print("Testing rows match:",
      len(X_test) == len(y_test))

# Final assignment verification

print("DATASET")
print("Shape:", df.shape)
print("Total students:", len(df))

print("\nPASS AND FAIL")
print(df["Pass"].value_counts())

print("\nTRAINING AND TESTING")
print("X_train:", len(X_train))
print("X_test:", len(X_test))
print("y_train:", len(y_train))
print("y_test:", len(y_test))

print("\nVERIFICATION")
print("Training match:", len(X_train) == len(y_train))
print("Testing match:", len(X_test) == len(y_test))

# Histogram ranges and number of students

counts, edges = __import__("numpy").histogram(
    df["Final_Marks"], bins=5
)

for i in range(5):
    print(
        round(edges[i], 1), "to",
        round(edges[i + 1], 1),
        "=", counts[i], "students"
    )

print("\nHighest marks:",
      df.loc[df["Final_Marks"].idxmax(), "Student_Name"])

print("Lowest marks:",
      df.loc[df["Final_Marks"].idxmin(), "Student_Name"])

print("\nStudents with attendance below 75%:")
print(df.loc[df["Attendance"] < 75,
             ["Student_Name", "Attendance"]])
