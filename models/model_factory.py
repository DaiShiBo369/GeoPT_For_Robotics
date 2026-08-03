from models import DynamicTransolver, Transolver


def get_model(args):
    model_dict = {
        'Transolver': Transolver,
        'DynamicTransolver': DynamicTransolver,
    }
    return model_dict[args.model].Model(args)
