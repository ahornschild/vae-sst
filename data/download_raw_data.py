import argparse
import copernicusmarine

VARIABLES = {
    "sst": "thetao",  # potential temperature, first layer (0.494 m)
    "ssh": "zos",     # sea surface height (2D, no depths)
}

parser = argparse.ArgumentParser()
parser.add_argument("year", type=int)
parser.add_argument("--var",choices=VARIABLES.keys(),default="sst")
args = parser.parse_args()

depth_kwargs = dict(minimum_depth=0.5,maximum_depth=0.5, coordinates_selection_method="nearest") if args.var=="sst" else {}

copernicusmarine.subset(
    dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
    variables=[VARIABLES[args.var]],
    start_datetime=f"{args.year}-01-01T00:00:00",
    end_datetime=f"{args.year}-12-31T23:59:59",
    output_filename=f"raw/{args.var}_glorys_{args.year}_0p083deg.nc",
    **depth_kwargs,
)