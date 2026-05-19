pipeline {
    agent any
    
    environment {
        PROJECT_PATH = "C:\\Users\\Ekaterina\\Desktop\\ml_pipeline"
    }
    
    stages {
        stage('Подготовка данных') {
            steps {
                echo '1. Подготовка данных'
                bat "C:\\Tools\\python_win.bat ${PROJECT_PATH}\\data_preparation.py"
            }
        }
        
        stage('Обучение модели') {
            steps {
                echo '2. Обучение модели'
                bat "C:\\Tools\\python_win.bat ${PROJECT_PATH}\\model_train.py"
            }
        }
        
        stage('Запуск сервиса') {
            steps {
                echo '3. Запуск сервиса'
                bat "start \"ML Service\" C:\\Tools\\python_win.bat ${PROJECT_PATH}\\model_serve.py"
                sleep time: 10, unit: 'SECONDS'
            }
        }
        
        stage('Тестирование сервиса') {
            steps {
                echo '4. Тестирование сервиса'
                bat "C:\\Tools\\python_win.bat ${PROJECT_PATH}\\test_request.py"
            }
        }
    }
    
    post {
        success {
            echo 'Все этапы выполнены успешно!'
        }
        failure {
            echo 'Ошибка! Проверьте логи выше.'
        }
    }
}