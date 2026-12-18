import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("Сравнение данных")
st.write("Загрузите baseline и new CSV-файлы.")

baseline_file = st.file_uploader("Baseline dataset", type=["csv"], key="baseline")

new_file = st.file_uploader("New dataset", type=["csv"], key="new")


if baseline_file is not None and new_file is not None:

    try:
        baseline = pd.read_csv(baseline_file)
        new = pd.read_csv(new_file)

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeError,
        ValueError,
    ) as error:

        st.error(f"Ошибка чтения CSV: {error}")
        st.stop()

    if baseline.empty or new.empty:
        st.warning("Один из файлов не содержит данных.")
        st.stop()

    st.header("Количество записей")

    col1, col2 = st.columns(2)

    col1.metric("Baseline", len(baseline))
    col2.metric("New", len(new))

    st.header("Статистика")

    st.subheader("Baseline")
    st.dataframe(baseline.describe(include="all"))

    st.subheader("New")
    st.dataframe(new.describe(include="all"))

    numeric_columns = (
        baseline.select_dtypes(include="number")
        .columns.intersection(new.select_dtypes(include="number").columns)
        .tolist()
    )

    if numeric_columns:

        column = st.selectbox("Выберите числовой признак", numeric_columns)

        baseline_values = baseline[column].dropna()
        new_values = new[column].dropna()

        if baseline_values.empty or new_values.empty:
            st.warning("В выбранном признаке нет данных для сравнения.")
            st.stop()

        st.header("Распределение признака")

        value_range = (
            min(baseline_values.min(), new_values.min()),
            max(baseline_values.max(), new_values.max()),
        )

        fig, ax = plt.subplots()

        ax.hist(
            baseline_values,
            bins=30,
            range=value_range,
            density=True,
            alpha=0.5,
            label="Baseline",
        )

        ax.hist(
            new_values, bins=30, range=value_range, density=True, alpha=0.5, label="New"
        )

        ax.set_xlabel(column)
        ax.set_ylabel("Плотность")
        ax.legend()

        st.pyplot(fig)
        plt.close(fig)

        st.header("Сравнение распределений")

        fig, ax = plt.subplots()

        ax.boxplot([baseline_values, new_values])

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Baseline", "New"])
        ax.set_ylabel(column)

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning("Нет общих числовых признаков.")

else:
    st.info("Загрузите оба CSV-файла.")
