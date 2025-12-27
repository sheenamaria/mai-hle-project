from src.pipeline import run_pipeline
from src.analysis import perform_raw_data_analysis
from src.visualization import visualize


def main():

    print(f"Running data analysis...")

    perform_raw_data_analysis()

    print(f"Finished data analysis.")

    print(f"Running pipeline...")

    run_pipeline()

    print(f"Finished pipeline.")

    print(f"Running visualization...")

    visualize()

    print(f"Finished visualization.")


if __name__ == "__main__":
    main()
