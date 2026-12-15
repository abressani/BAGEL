import argparse
from datetime import datetime, timezone
from pathlib import Path

from daneel.parameters import Parameters
from daneel.galaxies import morphology
from daneel.galaxies.ML_Classifier import GalaxyRandomForest, GalaxyCNN
from daneel.galaxies.investigate_cnn import GalaxyExplainer

def main():
    parser = argparse.ArgumentParser(description="Model and analyse exoplanet transits.")

    parser.add_argument("-i", "--input", dest="input_file", type=str, required=True, help="Input par file to pass")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("-d", "--detection", choices=["rf", "cnn"], default=None,
        help="Run a classifier: 'rf' = Random Forest galaxy morphology "
        "(settings from the 'random_forest' section of the input file); "
        "'cnn' = four-class PyTorch CNN (settings from the 'cnn' section)")
    actions.add_argument("-a", "--atmosphere", action="store_true", help="Run atmospheric characterisation")
    actions.add_argument("--dream", action="store_true", help="Train a GAN on GalaxyMNIST and generate synthetic galaxies "
        "(settings from the 'dream' section of the input file)")
    actions.add_argument("--explain", action="store_true", help="Explain CNN predictions on GalaxyMNIST using Grad-CAM "
         "(settings from the 'explain' section of the input file)")
    actions.add_argument("-g", "--galaxy", action="store_true", help="Plot a GalaxyMNIST galaxy and its radial brightness profile "
        "(data_root, split and index are read from the 'galaxy' section of the input file)")
    actions.add_argument("--btfr", choices=["model"], default=None, help="BTFR: 'model' = generate a synthetic dataset (section 'btfr: model'); "
         "'retrieve' = dynesty inference (section 'btfr: retrieve')")
    parser.add_argument("-o", "--output", default=None, help="Output image for --transit (default: lc.png) or --galaxy (default: galaxy.png)")
    parser.add_argument("-idx", "--index", type=int, default=None, help="GalaxyMNIST image index; only used with --galaxy when the "
        "input file's 'galaxy' section has no 'index'")
    args = parser.parse_args()

    """Launch Daneel"""
    start = datetime.now(timezone.utc)

    input_pars = Parameters(args.input_file).params


    if args.galaxy:
        from daneel.galaxies import plot_galaxy

        galaxy_pars = input_pars.get("galaxy")
        if not isinstance(galaxy_pars, dict):
            parser.error("input file must contain a 'galaxy' section")

        if galaxy_pars.get("data_root") is None:
            parser.error("'galaxy' section is missing: data_root")

        # The YAML takes priority; --index is only a fallback
        index = galaxy_pars.get("index")
        if index is None:
            index = args.index
        elif args.index is not None:
            print(f"Warning: using index {index} from the input file; ignoring --index {args.index}")
        if index is None:
            parser.error("no galaxy index given: set 'index' in the 'galaxy' section or pass --index")

        data_root = Path(galaxy_pars["data_root"]).expanduser()
        if not data_root.is_absolute():
            parser.error("galaxy.data_root must be an absolute path")

        out_name = galaxy_pars.get("output") or args.output or "galaxy.png"
        out_dir = galaxy_pars.get("output_dir")
        if out_dir is not None:
            output_path = Path(out_dir).expanduser() / out_name
        else:
            output_path = Path(out_name)

        result = plot_galaxy(data_root=data_root, split=galaxy_pars.get("split", "train"), index=index, output_path=output_path,
            show=False)
        print(f"Galaxy {result['index']} ({result['split']}): {result['class_name']}")
        print(f"Saved: {result['output_path']}")

    elif args.detection == "rf":

        rf_pars = input_pars.get("random_forest")
        if not isinstance(rf_pars, dict):
            parser.error("input file must contain a 'random_forest' section")
        if rf_pars.get("data_root") is None:
            parser.error("'random_forest' section is missing: data_root")
        if not Path(rf_pars["data_root"]).expanduser().is_absolute():
            parser.error("random_forest.data_root must be an absolute path")

        GalaxyRandomForest(rf_pars).run()

    elif args.detection == "cnn":

        cnn_pars = input_pars.get("cnn")
        if not isinstance(cnn_pars, dict):
            parser.error("input file must contain a 'cnn' section")
        if cnn_pars.get("data_root") is None:
            parser.error("'cnn' section is missing: data_root")
        if not Path(cnn_pars["data_root"]).expanduser().is_absolute():
            parser.error("cnn.data_root must be an absolute path")

        try:
            GalaxyCNN(cnn_pars).run()  # torch is imported only here
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))

    elif args.dream:

        dream_pars = input_pars.get("dream")
        if not isinstance(dream_pars, dict):
            parser.error("input file must contain a 'dream' section")
        if dream_pars.get("data_root") is None:
            parser.error("'dream' section is missing: data_root")
        if not Path(dream_pars["data_root"]).expanduser().is_absolute():
            parser.error("dream.data_root must be an absolute path")

        from daneel.dream import GalaxyGAN

        try:
            GalaxyGAN(dream_pars).run()
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))

    elif args.explain:

        explain_pars = input_pars.get("explain")
        if not isinstance(explain_pars, dict):
            parser.error("input file must contain an 'explain' section")

        if explain_pars.get("results_file") is None:
            parser.error("'explain' section is missing: results_file")

        from daneel.galaxies.investigate_cnn import GalaxyExplainer

        try:
            GalaxyExplainer(explain_pars).run()
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))

    elif args.btfr == "model":
        btfr_pars = input_pars.get("btfr")
        if not isinstance(btfr_pars, dict) or not isinstance(btfr_pars.get("model"), dict):
            parser.error("input file must contain a 'btfr' section with a 'model' subsection")

        from daneel.btfr.btfr_generator_class import BTFRGenerator

        try:
            BTFRGenerator(btfr_pars["model"]).run()
        except ValueError as exc:
            parser.error(str(exc))


    finish = datetime.now(timezone.utc)
    print(f"Daneel completed in {(finish - start).total_seconds():.2f}s")


if __name__ == "__main__":
    main()
