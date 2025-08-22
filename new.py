import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Life Expectancy Analysis Dashboard", page_icon="🌍", layout="wide", initial_sidebar_state="expanded")

@st.cache_data
def load_data():
    try:
        for path in ['Life Expectancy Data.csv', r'D:\nup and pd\Life Expectancy Data.csv', 'life expectancy data.csv']:
            try:
                df = pd.read_csv(path)
                break
            except FileNotFoundError:
                continue
        else:
            st.error("CSV file not found. Please ensure 'Life Expectancy Data.csv' is in the correct location.")
            return None
        
        df.columns = df.columns.str.strip()
        life_exp_mappings = {'Life expectancy': 'Life_expectancy', 'life expectancy': 'Life_expectancy', 
                           'LifeExpectancy': 'Life_expectancy', 'Life Expectancy': 'Life_expectancy'}
        df = df.rename(columns=life_exp_mappings)
        
        if 'Life_expectancy' not in df.columns:
            possible_cols = [col for col in df.columns if 'life' in col.lower() or 'expectancy' in col.lower()]
            if possible_cols:
                df = df.rename(columns={possible_cols[0]: 'Life_expectancy'})
            else:
                st.error(f"Life expectancy column not found. Available columns: {list(df.columns)}")
                return None
        
        return df.dropna(subset=['Life_expectancy'])
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

@st.cache_data
def preprocess_data(df):
    df_original = df.copy()
    df_imputed = df.copy()
    numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df_imputed.select_dtypes(include=['object']).columns.tolist()
    
    if 'Life_expectancy' in numeric_cols:
        numeric_cols.remove('Life_expectancy')
    
    missing_count = 0
    for col in numeric_cols:
        missing_before = df_imputed[col].isnull().sum()
        if missing_before > 0:
            df_imputed[col].fillna(df_imputed[col].median(), inplace=True)
            missing_count += missing_before
    
    for col in [c for c in categorical_cols if c not in ['Country']]:
        missing_before = df_imputed[col].isnull().sum()
        if missing_before > 0:
            mode_value = df_imputed[col].mode()[0] if not df_imputed[col].mode().empty else 'Unknown'
            df_imputed[col].fillna(mode_value, inplace=True)
            missing_count += missing_before
    
    return df_original, df_imputed, missing_count

@st.cache_data
def prepare_ml_data(df_imputed):
    try:
        X = df_imputed[[col for col in df_imputed.columns if col not in ['Country', 'Year', 'Life_expectancy']]].copy()
        y = df_imputed['Life_expectancy']
        
        categorical_features = X.select_dtypes(include=['object']).columns.tolist()
        if categorical_features:
            X = pd.get_dummies(X, columns=categorical_features, drop_first=True)
        
        X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median()).select_dtypes(include=[np.number])
        return X, y
    except Exception as e:
        st.error(f"Error preparing ML data: {str(e)}")
        return None, None

@st.cache_data
def train_models(X, y):
    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        linear_model = LinearRegression().fit(X_train, y_train)
        sgd_model = SGDRegressor(loss='squared_error', learning_rate='adaptive', eta0=0.01, 
                                max_iter=2000, tol=1e-4, random_state=42, alpha=0.0001).fit(X_train, y_train)
        
        linear_pred, sgd_pred = linear_model.predict(X_test), sgd_model.predict(X_test)
        linear_r2, sgd_r2 = r2_score(y_test, linear_pred), r2_score(y_test, sgd_pred)
        
        best_model = linear_model if linear_r2 > sgd_r2 else sgd_model
        best_model_name = "Linear Regression (OLS)" if linear_r2 > sgd_r2 else "SGD Regressor"
        
        return {
            'scaler': scaler, 'linear_model': linear_model, 'sgd_model': sgd_model,
            'X_test': X_test, 'y_test': y_test, 'linear_pred': linear_pred, 'sgd_pred': sgd_pred,
            'linear_r2': linear_r2, 'linear_mse': mean_squared_error(y_test, linear_pred),
            'linear_mae': np.mean(np.abs(y_test - linear_pred)),
            'sgd_r2': sgd_r2, 'sgd_mse': mean_squared_error(y_test, sgd_pred),
            'sgd_mae': np.mean(np.abs(y_test - sgd_pred)), 'feature_names': list(X.columns),
            'best_model': best_model, 'best_model_name': best_model_name, 'best_r2': max(linear_r2, sgd_r2)
        }
    except Exception as e:
        st.error(f"Error training models: {str(e)}")
        return None

def main():
    st.markdown('# 🌍 Life Expectancy Analysis Dashboard')
    
    with st.spinner("🔄 Loading and preprocessing data automatically..."):
        df = load_data()
        if df is None: st.stop()
        df_original, df_imputed, miss_value = preprocess_data(df)
    
    st.sidebar.header("🧭 Navigation")
    page = st.sidebar.selectbox("Choose a section:", 
        ["📊 Data Overview", "🔧 Data Preprocessing", "📈 Visualizations", 
         "🔍 Country Analysis", "🤖 Machine Learning", "🎯 Predictor"])
    
    if page == "📊 Data Overview":

        st.divider()
        st.subheader("📊 Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", f"{len(df_imputed):,}")
        col2.metric("Countries", f"{df_imputed['Country'].nunique()}")
        col3.metric("Year Range", f"{df_imputed['Year'].min()}-{df_imputed['Year'].max()}")
        col4.metric("Avg Life Expectancy", f"{df_imputed['Life_expectancy'].mean():.1f} years")
        
        st.divider()

        for title, data in [("🔍 Data Sample", df_imputed), ("📊 Statistical Summary", df_imputed.describe())]:
            st.subheader(title)
            st.dataframe(data, use_container_width=True)

        st.divider()

        st.subheader("📈 Data Quality")
        col2, _, _ = st.columns([4, 1, 1])
        with col2:
            missing_before = df_original.isnull().sum()[df_original.isnull().sum() > 0]
            if len(missing_before) > 0:
                missing_df = pd.DataFrame({
                    'Column': missing_before.index, 'Missing_Count': missing_before.values,
                    'Percentage': (missing_before.values / len(df_original) * 100).round(2)
                })
                st.dataframe(missing_df, use_container_width=True)
            else:
                st.success("✅ No missing values found!")
    
    elif page == "🔧 Data Preprocessing":
        st.header("🔧 Data Preprocessing")
        st.subheader("📋 Complete Data Comparison")
        
        tab1, tab2 = st.tabs(["📥 Before Imputation", "📤 After Imputation"])
        for tab, (label, data) in zip([tab1, tab2], [("Original", df_original), ("Processed", df_imputed)]):
            with tab:
                st.write(f"**{label} Dataset**: {len(data)} records")
                st.dataframe(data, use_container_width=True, height=400)
    
    elif page == "📈 Visualizations":
        st.header("📈 Interactive Visualizations")
        
        st.subheader("🔔 Life Expectancy Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            fig_hist = px.histogram(df_imputed, x='Life_expectancy', title='Life Expectancy Distribution', 
                                  nbins=30, color_discrete_sequence=['skyblue'])
            fig_hist.add_vline(x=df_imputed['Life_expectancy'].mean(), line_dash="dash", line_color="red",
                              annotation_text=f"Mean: {df_imputed['Life_expectancy'].mean():.1f}")
            st.plotly_chart(fig_hist, use_container_width=True)
        
        with col2:
            fig_box = (px.box(df_imputed, x='Status', y='Life_expectancy', title='Life Expectancy by Development Status', color='Status') 
                      if 'Status' in df_imputed.columns else px.box(df_imputed, y='Life_expectancy', title='Life Expectancy Box Plot'))
            st.plotly_chart(fig_box, use_container_width=True)
        
        st.subheader("📅 Time Series Analysis")
        yearly_avg = df_imputed.groupby('Year')['Life_expectancy'].mean().reset_index()
        fig_line = px.line(yearly_avg, x='Year', y='Life_expectancy', 
                          title='Global Average Life Expectancy Over Time', markers=True)
        st.plotly_chart(fig_line, use_container_width=True)
        
        st.subheader("🌍 Country Rankings")
        col1, col2 = st.columns(2)
        country_avg = df_imputed.groupby('Country')['Life_expectancy'].mean().sort_values(ascending=False)
        
        for col, (title, data, colors) in zip([col1, col2], [
            ('Top 10 Countries by Life Expectancy', country_avg.head(10), 'greens'),
            ('Bottom 10 Countries by Life Expectancy', country_avg.tail(10), 'reds')
        ]):
            with col:
                fig = px.bar(x=data.values, y=data.index, orientation='h', title=title, 
                           color=data.values, color_continuous_scale=colors)
                fig.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("🥧 Development Status Distribution")
        if 'Status' in df_imputed.columns:
            status_counts = df_imputed['Status'].value_counts()
            fig_pie = px.pie(values=status_counts.values, names=status_counts.index, 
                           title='Countries by Development Status',
                           color_discrete_sequence=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'])
        else:
            df_ranges = df_imputed.copy()
            df_ranges['Life_Range'] = pd.cut(df_ranges['Life_expectancy'], 
                                           bins=[0, 50, 65, 75, 100], 
                                           labels=['Low (0-50)', 'Medium (50-65)', 'High (65-75)', 'Very High (75+)'])
            range_counts = df_ranges['Life_Range'].value_counts()
            fig_pie = px.pie(values=range_counts.values, names=range_counts.index, 
                           title='Life Expectancy Range Distribution',
                           color_discrete_sequence=['#FF6B6B', '#FFD93D', '#6BCF7F', '#4D96FF'])
        
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)
        
        st.subheader("🔗 Correlation Analysis")
        numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns
        suggested_defaults = ['Life_expectancy', 'GDP', 'Adult_Mortality', 'Schooling', 'BMI']
        available_defaults = [col for col in suggested_defaults if col in numeric_cols][:6]
        
        correlation_cols = st.multiselect("Select variables for correlation analysis:",
                                        options=list(numeric_cols), default=available_defaults)
        
        if len(correlation_cols) > 1:
            corr_matrix = df_imputed[correlation_cols].corr()
            fig_heatmap = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                                  title="Correlation Heatmap", color_continuous_scale='RdBu_r')
            st.plotly_chart(fig_heatmap, use_container_width=True)
    
    elif page == "🔍 Country Analysis":
        st.header("🔍 Country Analysis")
        
        countries = sorted(df_imputed['Country'].unique())
        selected_countries = st.multiselect("Select countries to compare:", countries, 
                                          default=countries[:3] if len(countries) >= 3 else countries[:2])
        
        if selected_countries:
            country_data = df_imputed[df_imputed['Country'].isin(selected_countries)]
            
            st.subheader("📈 Life Expectancy Trends")
            fig_trends = px.line(country_data, x='Year', y='Life_expectancy', color='Country',
                               title='Life Expectancy Trends by Country', markers=True)
            st.plotly_chart(fig_trends, use_container_width=True)
            
            st.subheader("🔍 Scatter Plot Analysis")
            numeric_columns = df_imputed.select_dtypes(include=[np.number]).columns.tolist()
            suggested_x, suggested_y = ['GDP', 'Adult_Mortality', 'BMI', 'Schooling'], ['Life_expectancy']
            
            default_x = next((col for col in suggested_x if col in numeric_columns), numeric_columns[0] if numeric_columns else 'GDP')
            default_y = next((col for col in suggested_y if col in numeric_columns), 'Life_expectancy')
            
            col1, col2 = st.columns(2)
            with col1:
                x_axis = st.selectbox("Select X-axis variable:", options=numeric_columns, 
                                    index=numeric_columns.index(default_x) if default_x in numeric_columns else 0)
            with col2:
                y_axis = st.selectbox("Select Y-axis variable:", options=numeric_columns,
                                    index=numeric_columns.index(default_y) if default_y in numeric_columns else 0)
            
            if x_axis and y_axis:
                fig_scatter = px.scatter(country_data, x=x_axis, y=y_axis, color='Country',
                                       title=f'{y_axis.replace("_", " ").title()} vs {x_axis.replace("_", " ").title()}',
                                       hover_data=['Year'])
                fig_scatter.update_traces(marker=dict(size=8))
                st.plotly_chart(fig_scatter, use_container_width=True)
            
            st.subheader("📊 Country Statistics")
            stats_data = []
            for country in selected_countries:
                country_subset = country_data[country_data['Country'] == country]
                if len(country_subset) > 0:
                    stats_data.append({
                        'Country': country, 'Avg_Life_Expectancy': country_subset['Life_expectancy'].mean(),
                        'Min_Life_Expectancy': country_subset['Life_expectancy'].min(),
                        'Max_Life_Expectancy': country_subset['Life_expectancy'].max(),
                        'Std_Life_Expectancy': country_subset['Life_expectancy'].std()
                    })
            
            if stats_data:
                stats_df = pd.DataFrame(stats_data).round(2)
                st.dataframe(stats_df, use_container_width=True)
    
    elif page == "🤖 Machine Learning":
        st.header("🤖 Linear Regression vs SGD Regressor Comparison")
        
        with st.spinner("🔄 Training models..."):
            try:
                X, y = prepare_ml_data(df_imputed)
                if X is None or y is None:
                    st.error("Could not prepare data for machine learning.")
                    st.stop()
                models = train_models(X, y)
                if models is None:
                    st.error("Could not train models.")
                    st.stop()
            except Exception as e:
                st.error(f"Error in ML pipeline: {str(e)}")
                st.stop()

        st.subheader("📊 Performance Comparison")
        col1, col2, col3 = st.columns(3)
        
        for col, (title, prefix) in zip([col1, col2], [("📊 Linear Regression (OLS)", "linear"), ("🎯 SGD Regressor", "sgd")]):
            with col:
                st.markdown(title)
                st.metric("R² Score", f"{models[f'{prefix}_r2']:.4f}")
                st.metric("RMSE", f"{np.sqrt(models[f'{prefix}_mse']):.3f}")
                st.metric("MAE", f"{models[f'{prefix}_mae']:.3f}")
        
        with col3:
            st.markdown("🏆 Winner Analysis")
            if models['linear_r2'] > models['sgd_r2']:
                winner, improvement = "Linear Regression", ((models['linear_r2'] - models['sgd_r2']) / models['sgd_r2']) * 100
                st.success(f"🏆 {winner} wins!")
                st.success(f"R² better by: {improvement:.2f}%")
            elif models['sgd_r2'] > models['linear_r2']:
                winner, improvement = "SGD Regressor", ((models['sgd_r2'] - models['linear_r2']) / models['linear_r2']) * 100
                st.success(f"🏆 {winner} wins!")
                st.success(f"R² better by: {improvement:.2f}%")
            else:
                st.info("🤝 **It's a tie!**")
        
        st.subheader("📊 Model Performance Visualization")
        col1, col2 = st.columns(2)
        min_val, max_val = models['y_test'].min(), models['y_test'].max()
        
        for col, (title, pred_key, color) in zip([col1, col2], [
            (f"Linear Regression (OLS) - R² = {models['linear_r2']:.4f}", 'linear_pred', 'blue'),
            (f"SGD Regressor - R² = {models['sgd_r2']:.4f}", 'sgd_pred', 'orange')
        ]):
            with col:
                fig = px.scatter(x=models['y_test'], y=models[pred_key], title=title,
                               labels={'x': 'Actual Life Expectancy (years)', 'y': 'Predicted Life Expectancy (years)'})
                fig.add_shape(type="line", line=dict(dash="dash", color="red"), 
                            x0=min_val, y0=min_val, x1=max_val, y1=max_val)
                fig.update_traces(marker=dict(color=color, size=6))
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("⚖️ Comprehensive Model Comparison")
        comparison_data = {
            'Aspect': ['Algorithm Type', 'Solution Method', 'Computation', 'Memory Usage', 'R² Score', 'RMSE', 'MAE', 'Best For'],
            'Linear Regression (OLS)': [
                'Analytical', 'Closed-form solution', 'Matrix operations', 'Full dataset in memory',
                f'{models["linear_r2"]:.4f}', f'{np.sqrt(models["linear_mse"]):.3f}',
                f'{models["linear_mae"]:.3f}', 'Small-medium datasets'
            ],
            'SGD Regressor': [
                'Iterative', 'Gradient descent', 'Step-by-step learning', 'One sample at a time',
                f'{models["sgd_r2"]:.4f}', f'{np.sqrt(models["sgd_mse"]):.3f}',
                f'{models["sgd_mae"]:.3f}', 'Large datasets'
            ]
        }
        st.dataframe(pd.DataFrame(comparison_data), use_container_width=True)
    
    elif page == "🎯 Predictor":
        st.header("🎯 Life Expectancy Predictor")
        
        try:
            X, y = prepare_ml_data(df_imputed)
            models = train_models(X, y)
        except Exception as e:
            st.error(f"Error preparing models: {str(e)}")
            st.stop()
        
        st.info(f"🏆 **Using Best Model**: {models['best_model_name']} (R² = {models['best_r2']:.4f})")
        
        st.subheader("📝 Enter Country Characteristics")
        col1, col2, col3 = st.columns(3)
        feature_stats = X.describe()
        input_data = {}
        
        key_features = ['Adult_Mortality', 'BMI', 'GDP', 'Schooling', 'percentage_expenditure']
        available_features = [f for f in key_features if f in X.columns][:12]
        
        for i, feature in enumerate(available_features):
            if feature in feature_stats.columns:
                min_val, max_val, mean_val = (float(feature_stats.loc[stat, feature]) for stat in ['min', 'max', 'mean'])
                
                with [col1, col2, col3][i % 3]:
                    input_data[feature] = st.number_input(
                        f"{feature.replace('_', ' ').title()}:",
                        min_value=min_val, max_value=max_val, value=mean_val,
                        step=(max_val-min_val)/100, key=f"input_{feature}"
                    )
        
        for feature in models['feature_names']:
            if feature not in input_data:
                input_data[feature] = float(feature_stats.loc['50%', feature])
        
        if st.button("🔮 Predict with Best Model", type="primary"):
            try:
                input_df = pd.DataFrame([input_data])[models['feature_names']]
                input_scaled = models['scaler'].transform(input_df)
                prediction = models['best_model'].predict(input_scaled)[0]
                
                st.markdown(" 🎯 Prediction Result")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.success("🏆 Best Model Prediction")
                    for text in [f"{prediction:.1f} years", f"Model: {models['best_model_name']}", f"R² Score: {models['best_r2']:.1%}"]:
                        st.success(text)
                
                with col2:
                    global_avg = df_imputed['Life_expectancy'].mean()
                    st.info(" 📊 Analysis")
                    if prediction > global_avg:
                        st.info(f"🎉 {prediction - global_avg:.1f} years above global average!")
                    else:
                        st.info(f"⚠️ {global_avg - prediction:.1f} years below global average")
                    
                    for text in [f"Global average: {global_avg:.1f} years", f"Model Accuracy: {models['best_r2']:.1%}"]:
                        st.info(text)
                    
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
    
    st.markdown("---")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"Critical application error: {str(e)}")
        st.write("Please refresh the page and try again.")
