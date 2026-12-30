pipeline {
    agent any
    triggers { githubPush() }
    environment { IMAGE = 'ghcr.io/allaguiachraf7-droid/mlops-maintenance/api' }
    stages {
        stage('Install') {
            steps { sh 'python3 -m venv venv && . venv/bin/activate && pip install -r requirements-dev.txt' }
        }
        stage('Train') { steps { sh '. venv/bin/activate && python ci/entrainer_ci.py' } }
        stage('Test')  { steps { sh '. venv/bin/activate && pytest -v' } }
        stage('Build') { steps { sh 'docker build -f docker/Dockerfile -t $IMAGE:jenkins .' } }
        stage('Push') {
            when { expression { env.GIT_BRANCH?.endsWith('develop') } }
            steps {
                withCredentials([usernamePassword(credentialsId: 'ghcr',
                        usernameVariable: 'USER', passwordVariable: 'TOKEN')]) {
                    sh 'echo $TOKEN | docker login ghcr.io -u $USER --password-stdin && docker push $IMAGE:jenkins'
                }
            }
        }
    }
}
