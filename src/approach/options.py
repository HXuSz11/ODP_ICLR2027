"""Command-line options for the ODP learner, shared by both training schedules."""
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

from . import cub_stability, odp_utils


def parse_options(argv, refine=False):
    parser = ArgumentParser(allow_abbrev=False, formatter_class=ArgumentDefaultsHelpFormatter)
    group = parser.add_argument_group("Encoder and class statistics")
    group.add_argument("--N", type=int, default=10000, help="Samples per old Gaussian at the task boundary")
    group.add_argument("--S", type=int, default=64, help="Feature dimension")
    group.add_argument("--alpha", type=float, default=1.0)
    group.add_argument("--beta", type=float, default=1.0)
    group.add_argument("--lamb", type=float, default=10)
    group.add_argument("--lr-backbone", type=float, default=0.01)
    group.add_argument("--lr-adapter", type=float, default=0.01)
    group.add_argument("--multiplier", type=int, default=32)
    group.add_argument("--tau", type=float, default=2)
    group.add_argument("--shrink", type=float, default=0.0)
    group.add_argument("--sval-fraction", type=float, default=0.95)

    group = parser.add_argument_group("Prototype transport and classification")
    group.add_argument("--adaptation-strategy", choices=["none", "mean", "diag", "full"], default="full")
    group.add_argument("--distiller", choices=["linear", "mlp"], default="mlp")
    group.add_argument("--adapter", choices=["linear", "mlp"], default="mlp")
    group.add_argument("--criterion", choices=["ce", "proxy-nca", "proxy-yolo"], default="ce")
    group.add_argument("--nnet", choices=["vit", "resnet18", "resnet32"], default="resnet18")
    group.add_argument("--classifier", choices=["linear", "bayes", "nmc"], default="bayes",
                       help="Use bayes for Mahalanobis classification")
    group.add_argument("--distillation",
                       choices=["projected", "projected_bi", "logit", "feature", "none"], default="projected")
    group.add_argument("--smoothing", type=float, default=0.0)
    group.add_argument("--use-224", action="store_true")
    group.add_argument("--pretrained-net", action="store_true")
    group.add_argument("--normalize", action="store_true")
    group.add_argument("--dump", action="store_true")
    group.add_argument("--rotation", action="store_true")

    group = parser.add_argument_group("Feature alignment")
    group.add_argument("--lambda-bi", type=float)
    group.add_argument("--lambda-cycle", type=float, default=1.0)
    group.add_argument("--cycle-gradient", choices=("outer", "joint"), default="outer",
                       help="Update the outer map of each round trip or differentiate through both maps")
    group.add_argument("--lambda-iso", type=float, default=0.0)
    group.add_argument("--pair-preserve", action="store_true")
    group.add_argument("--lambda-pair", type=float, default=0.1)

    group = parser.add_argument_group("Distillation on old classes")
    group.add_argument("--aux-logit-kd", action="store_true")
    group.add_argument("--aux-logit-kd-weight", type=float)
    group.add_argument("--aux-logit-kd-tau", type=float)
    group.add_argument("--kd-rampup-fraction", type=float, default=0.3)
    group.add_argument("--drift-scale", type=float, default=1.0)
    group.add_argument("--drift-momentum", type=float, default=0.5)
    group.add_argument("--drift-proto-blend", action="store_true")

    group = parser.add_argument_group("Backbone transfer")
    group.add_argument("--use-transfer-backbone", action="store_true")
    group.add_argument("--transfer-backbone-weight", type=float, default=0.5)
    group.add_argument("--transfer-backbone-rampup-fraction", type=float, default=0.3)

    group = parser.add_argument_group("Confidence and prototype gates")
    group.add_argument("--kd-conflict-aware", action="store_true")
    group.add_argument("--kd-conflict-gamma", type=float, default=10.0)
    group.add_argument("--kd-conflict-wmin", type=float, default=0.2)
    group.add_argument("--kd-conflict-wmax", type=float, default=1.0)
    group.add_argument("--kd-gate-mode", choices=["off", "conflict", "proto", "hybrid", "conflict_only"], default="off")
    group.add_argument("--kd-proto-thresh", type=float, default=0.6)
    group.add_argument("--kd-proto-gamma", type=float, default=10.0)
    group.add_argument("--kd-floor-min", type=float, default=0.6)
    group.add_argument("--kd-floor-max", type=float, default=0.95)

    group = parser.add_argument_group("Head moving average")
    group.add_argument("--new-head-ema-kd", action="store_true")
    group.add_argument("--new-head-ema-m", type=float, default=0.99)
    group.add_argument("--new-head-ema-tau", type=float, default=2.0)
    group.add_argument("--new-head-ema-weight", type=float, default=0.5)

    group = parser.add_argument_group("Prototype contrast")
    group.add_argument("--proto-contrast", action="store_true")
    group.add_argument("--proto-contrast-weight", type=float, default=0.5)
    group.add_argument("--proto-contrast-margin", type=float, default=0.2)
    group.add_argument("--proto-contrast-topk", type=int, default=10)
    group.add_argument("--proto-contrast-metric", choices=["maha", "cos", "l2"], default="cos")
    group.add_argument("--proto-contrast-rampup-fraction", type=float, default=0.3)

    group = parser.add_argument_group("Ablations and diagnostics")
    group.add_argument("--print-gate-diag", action="store_true")
    group.add_argument("--ablation-mode", choices=("full", "bi_only", "kd_only"), default="full")
    group.add_argument("--adapt-train", action="store_true", help="Refit the projector after each task")
    group.add_argument("--no-adapt-train", dest="adapt_train", action="store_false")
    group.add_argument("--log-drift-every", type=int, default=0 if refine else 10,
                       help="Validation snapshot interval in epochs, zero disables logging")
    group.add_argument("--kd-boost-topk", type=int, default=0)
    group.add_argument("--kd-boost-factor", type=float, default=1.0)
    group.add_argument("--kd-boost-permute", action="store_true")
    parser.set_defaults(adapt_train=refine)
    odp_utils.add_arguments(group)
    cub_stability.add_arguments(parser)
    options = parser.parse_args(argv)
    if refine and (not options.adapt_train or options.log_drift_every):
        parser.error("odp_ptr requires refinement and disabled drift logging")
    if options.ablation_mode == "bi_only":
        options.distillation = "projected_bi"
        options.aux_logit_kd = False
    elif options.ablation_mode == "kd_only":
        options.distillation = "projected"
    return options
