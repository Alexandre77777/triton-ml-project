"""
FastAPI Gateway для Triton Inference Server (gRPC версия).
Этот модуль создаёт REST API, который принимает запросы от клиентов
и перенаправляет их в Triton Inference Server для получения предсказаний.

Имена слоёв модели определяются автоматически из метаданных Triton.
"""

# ═══════════════════════════════════════════════════════════════════
# ИМПОРТЫ
# ═══════════════════════════════════════════════════════════════════

from fastapi import FastAPI, HTTPException  # FastAPI — веб-фреймворк, HTTPException — для возврата ошибок
from pydantic import BaseModel, Field       # Pydantic — валидация входных данных из JSON
from typing import List, Union              # Типы: List — список, Union — один из нескольких типов
import tritonclient.grpc as grpcclient      # gRPC клиент для общения с Triton Server (порт 8001)
import numpy as np                          # NumPy — работа с числовыми массивами
import asyncio                              # asyncio.sleep — асинхронная пауза без блокировки
import pickle                               # pickle — загрузка сериализованных Python объектов (.pkl)
import os                                   # os — работа с переменными окружения и файловой системой

# ═══════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ
# ═══════════════════════════════════════════════════════════════════

# Адрес Triton сервера. os.getenv читает переменную окружения,
# если её нет — берёт значение по умолчанию "triton:8001"
# Порт 8001 — это gRPC порт Triton (8000 — HTTP, 8002 — метрики)
TRITON_URL = os.getenv("TRITON_URL", "triton:8001")

# Имя модели в Triton. Должно совпадать с названием папки в model_repository/
MODEL_NAME = os.getenv("MODEL_NAME", "california_housing")

# Максимальный размер батча. Если придёт 100 объектов — разобьём на батчи по 32
MAX_BATCH_SIZE = 32

# Путь к файлу scaler.pkl внутри контейнера
# Scaler нужен для нормализации данных перед отправкой в модель
SCALER_PATH = os.getenv("SCALER_PATH", "/models/california_housing/scaler.pkl")

# ═══════════════════════════════════════════════════════════════════
# СОЗДАНИЕ FASTAPI ПРИЛОЖЕНИЯ
# ═══════════════════════════════════════════════════════════════════

app = FastAPI(
    title="California Housing Price Prediction API",  # Заголовок в Swagger UI (/docs)
    description="API для предсказания цен на недвижимость",  # Описание в Swagger UI
    version="1.0.0"  # Версия API
)

# ═══════════════════════════════════════════════════════════════════
# ГЛОБАЛЬНЫЕ ПЕРЕМЕННЫЕ
# ═══════════════════════════════════════════════════════════════════

triton_client = None  # gRPC клиент Triton — инициализируется в startup()
scaler = None         # StandardScaler из sklearn — загружается в startup()
input_name = None     # Имя входного слоя модели — получаем из метаданных Triton
output_name = None    # Имя выходного слоя модели — получаем из метаданных Triton

# ═══════════════════════════════════════════════════════════════════
# МОДЕЛИ ДАННЫХ (Pydantic)
# Pydantic автоматически валидирует JSON и возвращает ошибку если данные некорректны
# ═══════════════════════════════════════════════════════════════════

class HousingFeatures(BaseModel):
    """
    Схема входных данных — 8 признаков дома для предсказания цены.
    Field(...) означает обязательное поле.
    ge=0 означает >= 0, le=100 означает <= 100.
    """
    MedInc: float = Field(..., ge=0)            # Медианный доход в районе (в десятках тысяч $)
    HouseAge: float = Field(..., ge=0, le=100)  # Средний возраст домов в районе (лет)
    AveRooms: float = Field(..., ge=0)          # Среднее количество комнат на дом
    AveBedrms: float = Field(..., ge=0)         # Среднее количество спален на дом
    Population: float = Field(..., ge=0)        # Население района
    AveOccup: float = Field(..., ge=0)          # Среднее количество жителей на дом
    Latitude: float                              # Широта (географическая координата)
    Longitude: float                             # Долгота (географическая координата)


class PredictRequest(BaseModel):
    """
    Схема запроса на предсказание.
    Union позволяет принять либо один объект, либо список объектов.
    """
    instances: Union[HousingFeatures, List[HousingFeatures]]


class PredictResponse(BaseModel):
    """Схема ответа с предсказаниями."""
    predictions: List[float]  # Список предсказанных цен (в сотнях тысяч $)
    count: int                # Количество предсказаний
    model: str                # Название модели которая сделала предсказание

# ═══════════════════════════════════════════════════════════════════
# STARTUP — выполняется один раз при запуске приложения
# ═══════════════════════════════════════════════════════════════════

@app.on_event("startup")  # Декоратор — эта функция вызовется при старте FastAPI
async def startup():
    """
    Инициализация при запуске:
    1. Загрузка scaler для нормализации данных
    2. Подключение к Triton Server
    3. Ожидание готовности модели
    4. Получение имён слоёв из метаданных модели
    """
    global triton_client, scaler, input_name, output_name  # Говорим Python что будем менять глобальные переменные
    
    print(f"🚀 Запуск API | Triton: {TRITON_URL}")  # Лог в консоль для отладки

    # ───────────── Загрузка Scaler ─────────────
    
    # Проверяем существует ли файл scaler.pkl
    if not os.path.exists(SCALER_PATH):
        # Если нет — выбрасываем ошибку, приложение не запустится
        raise RuntimeError(f"❌ Scaler не найден: {SCALER_PATH}")
    
    # Открываем файл в бинарном режиме ('rb' = read binary)
    with open(SCALER_PATH, 'rb') as f:
        # pickle.load() десериализует объект StandardScaler из файла
        scaler = pickle.load(f)
    print("✅ Scaler загружен")

    # ───────────── Подключение к Triton ─────────────
    
    # Создаём gRPC клиент для связи с Triton Server
    # verbose=False — не выводить подробные логи клиента
    triton_client = grpcclient.InferenceServerClient(url=TRITON_URL, verbose=False)

    # Цикл ожидания готовности Triton (макс 30 попыток × 2 сек = 60 сек)
    for attempt in range(30):
        try:
            # is_server_live() — проверяет что Triton сервер запущен
            # is_model_ready() — проверяет что модель загружена и готова
            if triton_client.is_server_live() and triton_client.is_model_ready(MODEL_NAME):
                print(f"✅ Модель '{MODEL_NAME}' готова")
                
                # ───────────── Получение имён слоёв из метаданных ─────────────
                
                # get_model_metadata() возвращает информацию о модели из Triton
                # включая имена, типы данных и размерности входов/выходов
                metadata = triton_client.get_model_metadata(MODEL_NAME)
                
                # Извлекаем имя первого (и единственного) входного слоя
                input_name = metadata.inputs[0].name
                
                # Извлекаем имя первого (и единственного) выходного слоя
                output_name = metadata.outputs[0].name
                
                # Логируем полученные имена для отладки
                print(f"📊 Слои модели — Input: '{input_name}', Output: '{output_name}'")
                
                return  # Выходим из функции — инициализация успешна
        except Exception as e:
            # Если ошибка (сервер ещё не запустился) — логируем и пробуем снова
            print(f"⏳ Попытка {attempt + 1}/30: {e}")
        
        # Асинхронная пауза 2 секунды
        # await — не блокирует другие задачи, в отличие от time.sleep()
        await asyncio.sleep(2)

    # Если дошли сюда — за 30 попыток не подключились, выбрасываем ошибку
    raise RuntimeError("❌ Не удалось подключиться к Triton!")

# ═══════════════════════════════════════════════════════════════════
# SHUTDOWN — выполняется при остановке приложения
# ═══════════════════════════════════════════════════════════════════

@app.on_event("shutdown")  # Декоратор — эта функция вызовется при остановке FastAPI
async def shutdown():
    """Корректное закрытие соединения с Triton при остановке."""
    if triton_client:           # Проверяем что клиент был создан
        triton_client.close()   # Закрываем gRPC соединение
        print("🔌 Соединение закрыто")

# ═══════════════════════════════════════════════════════════════════
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ═══════════════════════════════════════════════════════════════════

def features_to_numpy(instances: List[HousingFeatures]) -> np.ndarray:
    """
    Конвертирует список Pydantic объектов в NumPy массив.
    
    Пример:
        Вход: [HousingFeatures(MedInc=3.5, HouseAge=25, ...), ...]
        Выход: np.array([[3.5, 25, ...], [...]], dtype=float32)
    """
    return np.array([
        # List comprehension: для каждого объекта f создаём список из 8 признаков
        # Порядок признаков ВАЖЕН — должен совпадать с тем, на чём обучали модель
        [f.MedInc, f.HouseAge, f.AveRooms, f.AveBedrms,
         f.Population, f.AveOccup, f.Latitude, f.Longitude]
        for f in instances
    ], dtype=np.float32)  # float32 — требование ONNX/Triton для эффективности


def run_inference(data: np.ndarray) -> np.ndarray:
    """
    Отправляет данные в Triton и получает предсказания.
    
    Шаги:
    1. Создать объект входных данных (InferInput) с именем из метаданных
    2. Нормализовать данные через scaler
    3. Указать какой выход нужен (InferRequestedOutput) с именем из метаданных
    4. Вызвать infer() и получить результат
    """
    # Создаём входной тензор для Triton
    # input_name — имя входа, полученное из метаданных модели при старте
    # data.shape — размерность, например (5, 8) для 5 объектов
    # "FP32" — тип данных (32-битный float)
    inputs = [grpcclient.InferInput(input_name, data.shape, "FP32")]
    
    # Нормализуем данные: scaler.transform() применяет формулу (x - mean) / std
    # Это критически важно — модель обучалась на нормализованных данных!
    # astype(np.float32) гарантирует правильный тип
    inputs[0].set_data_from_numpy(scaler.transform(data).astype(np.float32))
    
    # Указываем какой выход хотим получить
    # output_name — имя выхода, полученное из метаданных модели при старте
    outputs = [grpcclient.InferRequestedOutput(output_name)]
    
    # Отправляем запрос в Triton через gRPC
    result = triton_client.infer(model_name=MODEL_NAME, inputs=inputs, outputs=outputs)
    
    # Извлекаем результат как NumPy массив по имени выходного слоя
    return result.as_numpy(output_name)

# ═══════════════════════════════════════════════════════════════════
# ЭНДПОИНТЫ API
# ═══════════════════════════════════════════════════════════════════

@app.get("/")  # HTTP GET запрос на корневой URL (http://localhost:8080/)
async def root():
    """Корневой эндпоинт — информация об API."""
    return {"message": "California Housing API", "docs": "/docs"}


@app.get("/health")  # HTTP GET запрос на /health
async def health():
    """
    Health check — проверка состояния сервиса.
    Используется Docker'ом, Kubernetes, load balancer'ами для мониторинга.
    """
    try:
        return {
            # Статус: healthy если Triton отвечает, иначе unhealthy
            "status": "healthy" if triton_client.is_server_live() else "unhealthy",
            # Готова ли модель принимать запросы
            "model_ready": triton_client.is_model_ready(MODEL_NAME),
            # Загружен ли scaler (если None — что-то пошло не так)
            "scaler_loaded": scaler is not None,
            # Имена слоёв модели (для отладки)
            "input_name": input_name,
            "output_name": output_name
        }
    except Exception as e:
        # Если ошибка при проверке — сервис нездоров
        return {"status": "unhealthy", "error": str(e)}


@app.post("/predict", response_model=PredictResponse)  # HTTP POST на /predict
async def predict(request: PredictRequest):
    """
    Основной эндпоинт — получение предсказаний цен на недвижимость.
    
    Принимает JSON вида:
    {"instances": {"MedInc": 3.5, ...}}           — один объект
    {"instances": [{"MedInc": 3.5}, {...}]}      — несколько объектов
    
    Возвращает:
    {"predictions": [2.5, 3.1], "count": 2, "model": "california_housing"}
    """
    try:
        # Приводим к списку: если пришёл один объект — оборачиваем в список
        # isinstance проверяет тип объекта
        instances = request.instances if isinstance(request.instances, list) else [request.instances]
        
        all_predictions = []  # Сюда собираем все предсказания
        
        # Обрабатываем батчами по MAX_BATCH_SIZE (32)
        # range(0, 100, 32) даёт: 0, 32, 64, 96
        for i in range(0, len(instances), MAX_BATCH_SIZE):
            # Срез: берём элементы от i до i+32
            batch = instances[i:i + MAX_BATCH_SIZE]
            
            # Конвертируем Pydantic объекты в NumPy массив
            data = features_to_numpy(batch)
            
            # Отправляем в Triton и получаем предсказания
            result = run_inference(data)
            
            # flatten() превращает [[2.5], [3.1]] в [2.5, 3.1]
            # round(..., 4) округляет до 4 знаков: 2.5234567 → 2.5235
            # extend добавляет элементы в конец списка
            all_predictions.extend([round(float(p), 4) for p in result.flatten()])

        # Формируем и возвращаем ответ
        return PredictResponse(
            predictions=all_predictions,        # Список предсказаний
            count=len(all_predictions),         # Сколько предсказаний
            model=MODEL_NAME                    # Какая модель использовалась
        )

    except Exception as e:
        # Если ошибка — возвращаем HTTP 500 с описанием
        # HTTPException автоматически формирует JSON: {"detail": "текст ошибки"}
        raise HTTPException(status_code=500, detail=str(e))