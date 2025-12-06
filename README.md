# Movie Data Insights Analyzer

## Overview

Movie Data Insights Analyzer is a Python data analysis project that explores patterns and trends in the TMDB 5000 Movie Dataset. This project demonstrates my ability to perform comprehensive data analysis using Python's data science stack, from data cleaning and preprocessing to statistical analysis and visualization.

The analysis answers three key research questions about movie industry trends, providing data-driven insights into what factors contribute to movie success across different genres, budgets, and directors.

[Software Demo Video](https://youtube.com/your-video-link-here)

## Development Environment

I developed this analysis using the following tools and libraries:

* **Python 3.9** - Programming language
* **Pandas 1.5.0** - Data manipulation and analysis
* **NumPy 1.23.0** - Numerical computing
* **Matplotlib 3.6.0** - Data visualization
* **Seaborn 0.12.0** - Statistical data visualization
* **Jupyter Notebook** - Interactive development environment
* **Visual Studio Code** - Code editor with Python extensions

## Dataset

The analysis uses the **TMDB 5000 Movie Dataset** from Kaggle, containing:
* 5000+ movie records from 1916-2017
* Features: title, release date, genres, budget, revenue, runtime, ratings
* Director and cast information
* User ratings and vote counts

## Useful Websites

* [Pandas Documentation](https://pandas.pydata.org/docs/) - Comprehensive Pandas reference
* [Matplotlib Tutorials](https://matplotlib.org/stable/tutorials/index.html) - Visualization guides
* [Kaggle Datasets](https://www.kaggle.com/datasets) - Source for TMDB dataset
* [Python Data Science Handbook](https://jakevdp.github.io/PythonDataScienceHandbook/) - Free online resource
* [Stack Overflow Pandas Tag](https://stackoverflow.com/questions/tagged/pandas) - Community Q&A

## Analysis Results

### Key Findings:
1. **Documentary and Biography** genres have the highest average ratings
2. **Runtime between 90-120 minutes** correlates with optimal ratings
3. **Christopher Nolan and Hayao Miyazaki** show consistent high ratings across genres
4. **Budget shows weak correlation** with ratings after $100 million threshold

### Visualizations Created:
* Genre rating trends over decades (line chart)
* Budget vs Rating scatter plot with regression line
* Director performance heatmap across genres
* Runtime distribution histogram
* Top-rated movies by decade (bar chart)

## Future Work

* Implement machine learning models to predict movie success
* Add sentiment analysis of movie reviews
* Create interactive web dashboard with Plotly/Dash
* Expand analysis to include streaming platform data
* Add natural language processing for genre classification
* Implement time series forecasting for rating trends