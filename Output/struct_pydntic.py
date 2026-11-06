from pydantic import BaseModel , Field,EmailStr


class Student(BaseModel):
  name:str=Field(
    min_length=2,
  )
  age:int =Field(
    gt=0,
    lt=100
  )
  profession:str | None =Field(
    default=None,
    min_length=2
  )
  rate:int |None=None
  email:EmailStr|None=None

student=Student(
  name="Shan",
  age=23,
  profession="Student"
)
print(student.age)
print(type(student.age))

data = student.model_dump()
json_data = student.model_dump_json()
print(data,json_data)