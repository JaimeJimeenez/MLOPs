# MLOps Project - Image Classification

Este proyecto implementa una solución de Machine Learning (MLOps) para clasificación de imágenes, abarcando desde el entrenamiento y seguimiento de experimentos hasta el despliegue del modelo mediante una API REST.

## Funcionalidades Principales

*   **Entrenamiento de Modelos:** Implementado con PyTorch y PyTorch Lightning (`src/train.py`, `src/model.py`), lo que permite un entrenamiento estructurado y escalable.
*   **Procesamiento de Datos:** Módulo de datos dedicado para la carga y transformación de imágenes (`src/data_module.py`).
*   **Seguimiento de Experimentos:** Integración con Weights & Biases (WandB) para el monitoreo de métricas, hiperparámetros y evolución del entrenamiento.
*   **API de Inferencia:** Despliegue del modelo entrenado utilizando FastAPI (`src/api.py`). Permite realizar predicciones a través de endpoints HTTP.
*   **Contenerización:** Configuración lista para usar con Docker y Docker Compose, facilitando la portabilidad y el despliegue.
*   **CI/CD:** Presenta un workflow para ejecutar los tests desarrollados en el proyecto

## Configuración y Lanzamiento (Entorno Local)

Existen dos formas principales de ejecutar este proyecto localmente: usando tu entorno Python directamente o mediante Docker.

### Opción 1: Entorno Virtual (Python)

1.  **Clonar el repositorio y navegar al directorio:**
    ```bash
    cd /ruta/al/proyecto
    ```

2.  **Crear y activar un entorno virtual (opcional pero recomendado):**
    
    Si se encuentra en entorno Linux o MacOS

    ```bash
        python -m venv venv
        source venv/bin/activate
    ```

    Si se encuentra en entorno Windows

    ```
    python -m venv venv
    venv\Scripts\activate
    ```

3.  **Instalar las dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Lanzar la API de inferencia (FastAPI):**
    ```bash
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
    ```
    Una vez lanzada, puedes acceder a la documentación interactiva de la API en: [http://localhost:8000/docs](http://localhost:8000/docs)

### Opción 2: Usando Docker (Recomendado)

Si tienes Docker y Docker Compose instalados, puedes levantar el proyecto completo con un solo comando:

1.  **Construir y levantar el contenedor:**
    ```bash
    docker-compose up --build
    ```
    La API estará disponible en el puerto `8000` de tu máquina local.

## Acerca del pipeline de CI/CD

El pipeline desarrollado para la implementación de CI/CD en el proyecto es simple y se divide en cuatro pasos:

1. Descarga del repositorio (`actions/checkout@v4`) para poder realizar las pruebas correspondientes
2. Uso de la versión de Python 3.10 (`actions/setup-python@v5`)
3. Instalación de dependencias
4. Ejecución de tests.

En entornos más complejos y con una infraestructura mayor se podría incluir un job para la prueba de conexión con los contenedores asociados a la misma red y garantizar que se comunican de manera satisfactoria.

Para un trabajo futuro, también se puede realizar auto despliegues configurando el repositorio y permitiendo que el workflow tenga la capacidad de hacer despliegues continuos.

## Autor

*   **Jaime Jimenez**

# Enlaces relevantes

- [Repositorio Github](https://github.com/JaimeJimeenez/MLOPs)
- [Reporte en W&B](https://wandb.ai/jaime-jimenez-nieto-universidad-politecnica-de-madrid/cvae-mnist-mlops/reports/An-lisis-del-impacto-de-la-dimensi-n-latente-en-un-CVAE---VmlldzoxNjg5MDUyMw)
