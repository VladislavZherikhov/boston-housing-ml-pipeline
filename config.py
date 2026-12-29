"""Общие настройки эксперимента и пространства поиска для классических моделей

Параметры sklearn и Optuna относятся к classic_ml
Архитектура MLP и её предобработка заданы в deep_learning.py
"""

from omegaconf import OmegaConf

config = {
    'general': {
        'experiment_name': 'boston housing',
        'run_name': "MLP baseline",
        'field': 'dl',  # classic_ml 
        'seed': 67,
        'n_jobs': -1,
    },

    # Каждая модель получает только те общие параметры, которые поддерживает
    'fixed_params': {
        'random_state': '${general.seed}',
        'n_jobs': '${general.n_jobs}'
    },

    'mlflow': {
        'enabled': True,
        'tracking_uri': "http://127.0.0.1:5001",
        'experiment_name': "${general.experiment_name}",
        'run_name': "${general.run_name}",
    },

    # В Joblib сохраняется весь sklearn Pipeline с обученными преобразованиями
    'joblib': {
        'enabled': True,
        # После оценки на тесте заново обучить сохраняемый пайплайн на всех строках
        'refit_on_full_data': True,
        'path': 'saved_models',
        'name': '${model}',
        'compress': 3,
        'log_to_mlflow': True,
    },

    'data': {
        'path': 'data/BostonHousing.csv',
        'target_column': 'medv',
        'binary_features': ['chas'],
        'ordinal_features': ['rad'],
        'test_size': 0.15,
    },

    'scale': False,
    'encode': False,

    'scaling': {
        'standard_scaler': True,
        'min_max_scaler': False,
        'robust_scaler': False,
    },

    'encoding': {
        'one_hot_encoding': True,
        'ordinal_encoding': False,
        'label_encoding': False,
        'target_encoding': False,
    },

    'validation': {
        'class_path': 'sklearn.model_selection.KFold',
        'scoring': 'neg_mean_squared_error',

        'params': {
            'n_splits': 5,
            'shuffle': True,
            'random_state': '${general.seed}'
        }
    },

    # При enabled=True Optuna решает для каждого испытания, применять ли PCA
    'pca': {
        'enabled': True,
        'params': {
            'n_components': {
                'type': 'float',
                'low': 0.80,
                'high': 0.99
            },
            'whiten': {
                'type': 'categorical',
                'choices': [True, False]
            }
        }
    },

    'optuna': {
        'direction': 'maximize',
        'n_trials': 100,
        'show_progress_bar': True,
    },

    'shap': {
        'background_size': 100,
        'enabled': True,
        'max_display': 21
    },

    'learning_curve': {
        'enabled': True,
        'train_sizes': [0.2, 0.4, 0.6, 0.8, 1.0],
        'shuffle': False,
        'random_state': '${general.seed}'
    },

    'deep_learning': {
        'batch_size': 32,
        'epochs': 500,
        'patience': 30
    },

    'model': 'catboost', # только для классик мл

    # class_path задаёт путь для импорта класса, params - пространство поиска Optuna
    # type выбирает suggest_int, suggest_float или suggest_categorical
    # log=True распределяет пробы по порядкам величины. fixed_params не подбираются
    'models': {

        'linear_regression': {
            'class_path': 'sklearn.linear_model.LinearRegression',

            'params': {
                "fit_intercept": {
                    "type": "categorical",
                    "choices": [True, False]
                },
                "positive": {
                    "type": "categorical",
                    "choices": [True, False]
                },
            }
        },

        'knn': {
            'class_path': 'sklearn.neighbors.KNeighborsRegressor',

            'params': {
                'n_neighbors': {
                    'type': 'int',
                    'low': 1,
                    'high': 20,
                },
                'weights': {
                    'type': 'categorical',
                    'choices': ['uniform', 'distance'],
                },
                'p': {
                    'type': 'int',
                    'low': 1,
                    'high': 5,
                },
            }
        },

        'lasso': {
            'class_path': 'sklearn.linear_model.Lasso',

            'params': {
                'alpha': {
                    'type': 'float',
                    'low': 0.0001,
                    'high': 100,
                    'log': True,
                },
                'fit_intercept': {
                    'type': 'categorical',
                    'choices': [True, False],
                },
                'max_iter': {
                    'type': 'int',
                    'low': 1000,
                    'high': 5000,
                },
                'tol': {
                    'type': 'float',
                    'low': 1e-05,
                    'high': 0.01,
                    'log': True,
                },
                'positive': {
                    'type': 'categorical',
                    'choices': [True, False],
                },
                'selection': {
                    'type': 'categorical',
                    'choices': ['cyclic', 'random'],
                },
            }
        },

        'ridge': {
            'class_path': 'sklearn.linear_model.Ridge',
            'params': {
                'alpha': {
                    'type': 'float',
                    'low': 1e-4,
                    'high': 1e4,
                    'log': True,
                },
                'fit_intercept': {
                    'type': 'categorical',
                    'choices': [True, False],
                },
                'positive': {
                    'type': 'categorical',
                    'choices': [True, False],
                },
            }
        },

        'elastic_net': {
            'class_path': 'sklearn.linear_model.ElasticNet',
            'fixed_params': {
                'max_iter': 50000,
            },
            'params': {
                'alpha': {
                    'type': 'float',
                    'low': 1e-4,
                    'high': 100,
                    'log': True,
                },
                'l1_ratio': {
                    'type': 'float',
                    'low': 0.05,
                    'high': 0.95,
                },
                'fit_intercept': {
                    'type': 'categorical',
                    'choices': [True, False],
                },
                'positive': {
                    'type': 'categorical',
                    'choices': [True, False],
                },
                'selection': {
                    'type': 'categorical',
                    'choices': ['cyclic', 'random'],
                },
            }
        },

        'random_forest': {
            'class_path': 'sklearn.ensemble.RandomForestRegressor',

            'params': {
                'n_estimators': {
                    'type': 'int',
                    'low': 1,
                    'high': 500,
                },
                'max_depth': {
                    'type': 'categorical',
                    'choices': [None, 10, 20, 30],
                },
                'min_samples_split': {
                    'type': 'int',
                    'low': 2,
                    'high': 10,
                },
                'min_samples_leaf': {
                    'type': 'int',
                    'low': 1,
                    'high': 10,
                },
                'max_features': {
                    'type': 'categorical',
                    'choices': [1.0, 'sqrt', 'log2'],
                },
                'min_impurity_decrease': {
                    'type': 'float',
                    'low': 0.0,
                    'high': 0.1,
                },
            }
        },

        'xgboost': {
            'class_path': 'xgboost.XGBRegressor',

            'params': {
                'n_estimators': {
                    'type': 'int',
                    'low': 50,
                    'high': 1000,
                },
                'learning_rate': {
                    'type': 'float',
                    'low': 0.01,
                    'high': 0.3,
                    'log': True,
                },
                'max_depth': {
                    'type': 'int',
                    'low': 2,
                    'high': 10,
                },
                'grow_policy': {
                    'type': 'categorical',
                    'choices': ['depthwise', 'lossguide'],
                },
                'max_leaves': {
                    'type': 'int',
                    'low': 2,
                    'high': 100,
                },
                'max_bin': {
                    'type': 'int',
                    'low': 32,
                    'high': 512,
                },
                'min_child_weight': {
                    'type': 'int',
                    'low': 1,
                    'high': 10,
                },
                'gamma': {
                    'type': 'float',
                    'low': 0,
                    'high': 10,
                },
                'reg_alpha': {
                    'type': 'float',
                    'low': 1e-08,
                    'high': 10,
                    'log': True,
                },
                'reg_lambda': {
                    'type': 'float',
                    'low': 1e-08,
                    'high': 100,
                    'log': True,
                },
                'subsample': {
                    'type': 'float',
                    'low': 0.5,
                    'high': 1.0,
                },
                'colsample_bytree': {
                    'type': 'float',
                    'low': 0.5,
                    'high': 1.0,
                },
            }
        },

        'lightgbm': {
            'class_path': 'lightgbm.LGBMRegressor',
            'fixed_params': {
                'objective': 'regression',
                'verbosity': -1,
            },
            'params': {
                'n_estimators': {
                    'type': 'int',
                    'low': 50,
                    'high': 1000,
                },
                'learning_rate': {
                    'type': 'float',
                    'low': 0.01,
                    'high': 0.3,
                    'log': True,
                },
                'num_leaves': {
                    'type': 'int',
                    'low': 4,
                    'high': 64,
                },
                'max_depth': {
                    'type': 'int',
                    'low': 3,
                    'high': 10,
                },
                'min_child_samples': {
                    'type': 'int',
                    'low': 2,
                    'high': 30,
                },
                'min_child_weight': {
                    'type': 'float',
                    'low': 1e-3,
                    'high': 10,
                    'log': True,
                },
                'min_split_gain': {
                    'type': 'float',
                    'low': 0.0,
                    'high': 1.0,
                },
                'max_bin': {
                    'type': 'int',
                    'low': 32,
                    'high': 255,
                },
                'subsample': {
                    'type': 'float',
                    'low': 0.6,
                    'high': 1.0,
                },
                'subsample_freq': {
                    'type': 'int',
                    'low': 1,
                    'high': 7,
                },
                'colsample_bytree': {
                    'type': 'float',
                    'low': 0.5,
                    'high': 1.0,
                },
                'reg_alpha': {
                    'type': 'float',
                    'low': 1e-8,
                    'high': 10,
                    'log': True,
                },
                'reg_lambda': {
                    'type': 'float',
                    'low': 1e-8,
                    'high': 100,
                    'log': True,
                },
            }
        },

        'catboost': {
            'class_path': 'catboost.CatBoostRegressor',
            'fixed_params': {
                'random_seed': '${general.seed}',
                'thread_count': '${general.n_jobs}',
                'loss_function': 'RMSE',
                'bootstrap_type': 'Bayesian',
                'verbose': False,
                'allow_writing_files': False,
            },
            'params': {
                'iterations': {
                    'type': 'int',
                    'low': 50,
                    'high': 1000,
                },
                'learning_rate': {
                    'type': 'float',
                    'low': 0.01,
                    'high': 0.3,
                    'log': True,
                },
                'depth': {
                    'type': 'int',
                    'low': 3,
                    'high': 8,
                },
                'l2_leaf_reg': {
                    'type': 'float',
                    'low': 1e-3,
                    'high': 100,
                    'log': True,
                },
                'random_strength': {
                    'type': 'float',
                    'low': 1e-3,
                    'high': 10,
                    'log': True,
                },
                'bagging_temperature': {
                    'type': 'float',
                    'low': 0.0,
                    'high': 10.0,
                },
                'rsm': {
                    'type': 'float',
                    'low': 0.5,
                    'high': 1.0,
                },
                'border_count': {
                    'type': 'int',
                    'low': 32,
                    'high': 255,
                },
                'feature_border_type': {
                    'type': 'categorical',
                    'choices': ['GreedyLogSum', 'Median', 'Uniform'],
                },
                'leaf_estimation_iterations': {
                    'type': 'int',
                    'low': 1,
                    'high': 5,
                },
                'score_function': {
                    'type': 'categorical',
                    'choices': ['Cosine', 'L2'],
                },
                'boosting_type': {
                    'type': 'categorical',
                    'choices': ['Plain', 'Ordered'],
                },
            }
        },
    }

}

config = OmegaConf.create(config)
