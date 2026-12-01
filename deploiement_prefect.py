"""Déploiements Prefect : planification des flows du pipeline."""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import flow_all, flow_code, flow_evaluate, flow_train

if __name__ == "__main__":
    deploy_all = flow_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis")],
        tags=["mlops", "full-pipeline"],
    )
    deploy_code = flow_code.to_deployment(
        name="ml-pipeline-code",
        tags=["mlops", "code-quality"],
    )
    deploy_evaluate = flow_evaluate.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["mlops", "evaluation"],
    )
    deploy_train = flow_train.to_deployment(
        name="ml-pipeline-train",
        tags=["mlops", "training"],
    )
    serve(deploy_all, deploy_code, deploy_evaluate, deploy_train)
