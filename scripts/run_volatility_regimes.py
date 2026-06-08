"""TODO: run_volatility_regimes script entry point."""
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to config file")
    args = parser.parse_args()
    print(f"Running run_volatility_regimes with config: {args.config}")
    # TODO: implement

if __name__ == "__main__":
    main()
