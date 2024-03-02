import os
import app.model.model as script
from fastapi import FastAPI, File, UploadFile, HTTPException, logger
import shutil
import pandas as pd
directory_path = os.path.dirname(os.path.abspath(__file__))


app = FastAPI()

@app.get("/")
def root():
    return {"Health Check": "OK!"}
    
#end point to upload
@app.post("/upload/")
async def upload_files(files: list[UploadFile] = File(...), UID: str = "", prediction_length: int = ""):
    try:
        upload_path = os.path.join(directory_path, "data", "imports", UID)
        os.makedirs(upload_path, exist_ok=True)

        budget_path = ""
        actual_path = ""

        for index, file in enumerate(files):
            # Create subfolders based on the order/index of the file
            file_type = "Budget" if index == 0 else "Actual"
            file_subpath = os.path.join(upload_path, file_type)
            os.makedirs(file_subpath, exist_ok=True)
            file_path = os.path.join(file_subpath, file.filename)

            with open(file_path, "wb") as file_object:
                shutil.copyfileobj(file.file, file_object)

                if index == 0:
                    budget_path = os.path.join(upload_path, "Budget", file.filename)
                else:
                    actual_path = os.path.join(upload_path, "Actual", file.filename)

        if not budget_path or not actual_path:
            raise HTTPException(status_code=400, detail="Both budget and actual files must be provided.")

        #Function1
        train_data = script.Uploading_Preprocessing(budget_path, actual_path, UID)

        #Class1 - TimeSeriesDataProcessor
        data_processor = script.TimeSeriesDataProcessor(train_data, prediction_length, UID)
        future_days, ts_train = data_processor.process_data()

        autogluon_path = os.path.join(directory_path, "model", "autogluon", UID)
        os.makedirs(autogluon_path, exist_ok=True)
        save_path = os.path.join(directory_path, "data", "forecast", UID)
        os.makedirs(save_path, exist_ok=True)

        #Class2 - ModelTraining_Forecast
        ModelTrainer = script.ModelTraining_Forecast(ts_train, prediction_length, autogluon_path, save_path, future_days)
        ModelTrainer.PredictForecast()

    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

    