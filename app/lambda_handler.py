"""Adaptador AWS Lambda para a aplicação FastAPI."""

from mangum import Mangum

from app.main import app

# O lifespan do FastAPI mantém os serviços carregados entre invocações quentes.
handler = Mangum(app, lifespan="auto")
