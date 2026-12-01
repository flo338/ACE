from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from ace.db.database import DB_PATH
from ui.catalog import (
    METHOD_FAMILIES,
    MODEL_PRESETS,
    MODELS_DIR,
    TARGETS,
    RegressionModels,
    Target,
)
from ui.forms import RateForm
from ui.jobs import JobManager, RatingRunner
from ui.repository import SORTS, RatingsQuery, RatingsRepository
from ui.statistics import COMPARISONS, Statistics, StatisticsQuery
from ui.views import RatingView, Templates

STATIC_DIR = Path(__file__).parent / "static"
# The Sec-Fetch-Site values of a request from this site or typed by the user.
SAME_SITE = frozenset({"same-origin", "none"})
THEMES = frozenset({"light", "dark"})
THEME_COOKIE = "theme"


def create_app(
    *,
    db_path: Path = DB_PATH,
    runner: RatingRunner | None = None,
    models_dir: Path = MODELS_DIR,
) -> FastAPI:
    app = FastAPI(title="ACE", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    templates = Templates()
    repository = RatingsRepository(db_path=db_path)
    models = RegressionModels(directory=models_dir)
    jobs = JobManager(runner=runner or RatingRunner(db_path=db_path))
    app.state.jobs = jobs

    def render(
        request: Request, name: str, status_code: int = 200, **context: object
    ) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request, name=name, context=context, status_code=status_code
        )

    def rate_page(
        request: Request, form: RateForm, status_code: int = 200
    ) -> HTMLResponse:
        return render(
            request,
            "rate.html",
            status_code=status_code,
            form=form,
            families=METHOD_FAMILIES.values(),
            presets=MODEL_PRESETS,
            targets=TARGETS.values(),
            regressions={
                key: models.for_target(target) for key, target in TARGETS.items()
            },
        )

    def find_target(key: str) -> Target:
        if key not in TARGETS:
            raise HTTPException(status_code=404, detail=f"No target {key!r}.")
        return TARGETS[key]

    @app.get("/")
    def rate_form(request: Request) -> HTMLResponse:
        return rate_page(request=request, form=RateForm(models=models))

    @app.post("/")
    async def rate(request: Request) -> Response:
        if request.headers.get("sec-fetch-site", "none") not in SAME_SITE:
            raise HTTPException(status_code=403, detail="Cross-site form refused.")
        form = RateForm.parse(body=await request.body(), models=models)
        rate_request = form.validate()
        if rate_request is None:
            return rate_page(request=request, form=form, status_code=400)
        job = jobs.submit(rate_request)
        return RedirectResponse(url=f"/jobs/{job.id}", status_code=303)

    @app.get("/theme/{theme}")
    def set_theme(theme: str, back: str = Query(default="/", alias="next")) -> Response:
        if theme not in THEMES:
            raise HTTPException(status_code=404, detail=f"No theme {theme!r}.")
        local = back.startswith("/") and not back.startswith("//") and "\\" not in back
        response = RedirectResponse(url=back if local else "/", status_code=303)
        response.set_cookie(
            key=THEME_COOKIE, value=theme, max_age=365 * 24 * 3600, samesite="lax"
        )
        return response

    @app.get("/jobs")
    def job_list(request: Request) -> HTMLResponse:
        return render(request, "jobs.html", jobs=jobs.all())

    @app.get("/jobs/{job_id:int}")
    def job_page(request: Request, job_id: int) -> HTMLResponse:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="No such job in this session.")
        views = {
            run.target.key: RatingView.of(target=run.target, rating=run.outcome.rating)
            for run in job.runs
            if run.outcome is not None
        }
        return render(request, "job.html", job=job, views=views)

    @app.get("/ratings")
    def ratings(
        request: Request,
        target: str = "factuality",
        q: str = "",
        method: str = "",
        label: str = "",
        sort: str = "",
        page: str = "",
    ) -> HTMLResponse:
        query = RatingsQuery.parse(
            target=find_target(target),
            text=q,
            method=method,
            label=label,
            sort=sort,
            page=page,
        )
        summaries = repository.summaries(
            target=query.target, text=query.text, method_id=query.method_id
        )
        return render(
            request,
            "ratings.html",
            query=query,
            result=query.apply(summaries),
            methods=repository.methods(query.target),
            targets=TARGETS.values(),
            sorts=SORTS,
        )

    @app.get("/statistics")
    def statistics(
        request: Request,
        target: str = "factuality",
        method: str = "",
        country: str = "",
        media_type: str = "",
        label: str = "",
        compare: str = "",
    ) -> HTMLResponse:
        query = StatisticsQuery.parse(
            target=find_target(target),
            method=method,
            country=country,
            media_type=media_type,
            label=label,
            compare=compare,
        )
        stats = Statistics(
            query=query,
            observations=repository.observations(query.target),
            dimensions=query.target.table.dimensions,
        )
        return render(
            request,
            "statistics.html",
            query=query,
            stats=stats,
            methods=repository.methods(query.target),
            targets=TARGETS.values(),
            comparisons=COMPARISONS,
        )

    @app.get("/ratings/{target}/{rating_id:int}")
    def rating(request: Request, target: str, rating_id: int) -> HTMLResponse:
        detail = repository.detail(target=find_target(target), rating_id=rating_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="No such rating.")
        view = RatingView.of(target=detail.target, rating=detail.rating)
        return render(request, "rating.html", detail=detail, view=view)

    @app.exception_handler(StarletteHTTPException)
    async def error_page(
        request: Request, error: StarletteHTTPException
    ) -> HTMLResponse:
        return render(request, "error.html", status_code=error.status_code, error=error)

    return app
