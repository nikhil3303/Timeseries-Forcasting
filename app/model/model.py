#Imports
import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
from autogluon.timeseries.utils.forecast import get_forecast_horizon_index_ts_dataframe
import os

def Uploading_Preprocessing(budget_path, actual_path, UID):
    #Import Budget and Actual from the data path.
    #The data path is where the files are saved locally in cloud after uploading.
    budget_path = r"{}".format(budget_path)
    actual_path = r"{}".format(actual_path)
    
    Budget = pd.read_csv(budget_path)
    Actual = pd.read_csv(actual_path)

    #The Timestamp entries need to be converted into PandasDateTime for processing 
    Budget['Earliest Date'] = pd.to_datetime(Budget['Earliest Date'])
    Actual['Earliest Date'] = pd.to_datetime(Actual['Earliest Date'])

    #------Pre-Processing starts--------------

    # Since no data for Budget and very less data for Actual before '01-01-2021'
    Actual = Actual.loc[Actual['Earliest Date'] >= '01-01-2021']

    ''' The existing data is merged with a DateTable containing dates from the earliest date to the latest date of the data entries.
    This is done instead of normally changing frequency is because of the fact that, for some reason downsampling and upsampling doesn't work with Pandas library due to the missing data and irregular frequency'''
    def DateTableAdd(Dataframe_for_updation):
        DateTable = pd.DataFrame()
        DateTable['Earliest Date'] = pd.date_range(start="2021-01-01", end="2023-12-31")
        UpdatedDF = pd.merge(DateTable, Dataframe_for_updation, on='Earliest Date', how='outer')
        return UpdatedDF

    UpdatedBudget = DateTableAdd(Budget)
    UpdatedActual = DateTableAdd(Actual)

    # Since we added dates in the index for days on which there are is no data, the default value assigned to the dates is NaN (Not a Number).
    # So we replace Nan with 0, followed by setting the timestamp as the index of the DataFrame which will be helpful in resampling and will anyway be resetted later
    UpdatedActual = UpdatedActual.fillna(0)
    UpdatedBudget = UpdatedBudget.fillna(0)
    UpdatedBudget = UpdatedBudget.set_index('Earliest Date')
    UpdatedActual = UpdatedActual.set_index('Earliest Date')

    ''' There can be a potential increase in accuracy if we consider Budget to be a time-varying covariate(means that it is not a static feature, which can better train the model[ON PAPER])
    This is because, when a company puts a Budget for the future, it is mostly based on the interal and external affairs(Like who's gonna slack off, new recruits, who is or will be on leave, Geopolitical things, etc).
    All these factors will affect the revenue of the company but the data representing this is a limiting factor
    But there is a chance that the Budget might have captured these things and may carry these variables'''

    train_data = pd.merge(UpdatedActual, UpdatedBudget, on='Earliest Date', how='outer')

    '''The second covariates which is considered is the lag features. Lag features are values at prior timesteps that are considered useful because they are created on the assumption that
    what happened in the past can influence or contain a sort of intrinsic information about the future. Since our frequency will be 4 Days(data every 4 days - downsampled from 1 week frequency),
    the data on a particular day will have lag feature data for past three days.'''

    train_data['lag_1'] = train_data['Sum of Paid Value'].shift(-1)
    train_data['lag_2'] = train_data['Sum of Paid Value'].shift(-2)
    train_data['lag_3'] = train_data['Sum of Paid Value'].shift(-3)

    # ----- Resampling  ----
    # The Actual data initially had a frequency of 1 Week, Budget had a daily frequency.
    # The reason for downsampling is:
        # 1. Common frequency for both Actual and Budget
        # 2. The main reason is because, the weekly frequency barely had any datapoints for the model to capture. It also did not have any repeating patterns. Resampling, particularly in this case 1 Week to 4 Days 
                # added additional insights about the data and provided a repeating pattern, with which the model's accuracy is increased many folds.
    train_data = train_data.resample('4D').sum()

    ''' Since the autogluon library supports multiple timeseries stacked on top of each other, it is required to uniquely identify them with an ID column.
    Our dataset only contains data for only one timeserie so we need to add an ID column with an arbitary value, same for every row. It is also be useful 
    for us to be able to save each user's models with an associated UniqueID, with which we can just call the saved model and save us from the time and pain of retraining the model'''
    train_data['id'] = UID
    train_data = train_data.reset_index() #Resetting so that it can be converted into columns which are inputted into TimeSeriesDataFrame function to create TimeSeriesDataFrame

    return train_data

class TimeSeriesDataProcessor:
    def __init__(self, train_data, prediction_length, UID):
        self.ts_train = TimeSeriesDataFrame.from_data_frame(
            train_data,
            id_column='id',
            timestamp_column="Earliest Date"
        )
        self.prediction_length = prediction_length
        self.UID = UID

    def _day_of_week(self, timestamp):
        return timestamp.isoweekday()

    def _is_twixmas(self, timestamp):
        if timestamp.month == 1 and timestamp.day == 1:  # New year
            return 2
        elif timestamp.month == 12 and timestamp.day == 25:  # Christmas
            return 2
        elif timestamp.month == 12 and 25 <= timestamp.day <= 31:  # Twixmas
            return 1
        else:
            return 0

    def _known_covariates_create(self):
        future_index = get_forecast_horizon_index_ts_dataframe(self.ts_train, self.prediction_length)
        current_timestamp = self.ts_train.index.get_level_values("timestamp")
        future_timestamps = future_index.get_level_values("timestamp")
        future_days = pd.DataFrame(index=future_index)

        DAYS_OF_WEEK = current_timestamp.map(self._day_of_week)
        FUTURE_DAYS_OF_WEEK = future_timestamps.map(self._day_of_week)
        FUTURE_TWIXMAS = future_timestamps.map(self._is_twixmas)
        TWIXMAS = current_timestamp.map(self._is_twixmas)

        future_days["Day_of_Week"] = FUTURE_DAYS_OF_WEEK.astype(int)
        future_days['twixmas'] = FUTURE_TWIXMAS.astype(int)
        self.ts_train['Day_of_Week'] = DAYS_OF_WEEK.astype(int)
        self.ts_train['twixmas'] = TWIXMAS.astype(int)

        return self.ts_train, future_days

    def process_data(self):
        ts_train, future_days = self._known_covariates_create()
        return future_days, ts_train
    
    #USAGE -> data_processor = TimeSeriesDataProcessor(train_data, prediction_length)
                #   future_days, ts_train = data_processor.process_data()

class ModelTraining_Forecast:
    def __init__(self, ts_train, prediction_length, autogluon_path, save_path, future_days):
        self.ts_train = ts_train
        self.prediction_length = prediction_length
        self.autogluon_path = autogluon_path
        self.save_path = os.path.join(save_path, "prediction.csv")
        self.future_days = future_days

    def _training_and_fitting(self):
        predictor = TimeSeriesPredictor(
            prediction_length = self.prediction_length,
            path = self.autogluon_path,
            target="Sum of Paid Value",
            eval_metric="MASE",
            freq='4D',
            known_covariates_names=["Day_of_Week", 'twixmas']
            )

        predictor.fit(
            self.ts_train,
            presets="best_quality",
            time_limit=10800,
            num_val_windows = 3,
            val_step_size = 52,
            refit_full = True
        )

    def _prediction(self):
        Predictor = TimeSeriesPredictor.load(self.autogluon_path)
        prediction = Predictor.predict(self.ts_train, self.future_days)
        prediction.to_csv(self.save_path)

    def PredictForecast(self):
        self._training_and_fitting()
        self._prediction()
        print("Successfully Predicted")