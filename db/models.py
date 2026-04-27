from sqlalchemy import Boolean, ForeignKey, Integer, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.base import Base


class Api(Base):
    __tablename__ = "apis"

    id:          Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    spec_id:     Mapped[str] = mapped_column(Text, nullable=False, index=True)
    release:     Mapped[str] = mapped_column(Text, nullable=False)
    api_name:    Mapped[str] = mapped_column(Text, nullable=False)
    api_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    base_path:   Mapped[str | None] = mapped_column(Text, nullable=True)

    data_types: Mapped[list["DataType"]] = relationship(back_populates="api", cascade="all, delete-orphan")
    endpoints:  Mapped[list["Endpoint"]] = relationship(back_populates="api", cascade="all, delete-orphan")


class DataType(Base):
    __tablename__ = "data_types"

    id:          Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    api_id:      Mapped[int] = mapped_column(ForeignKey("apis.id"), nullable=False, index=True)
    type_name:   Mapped[str] = mapped_column(Text, nullable=False)
    spec_id:     Mapped[str] = mapped_column(Text, nullable=False)
    release:     Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    api:        Mapped["Api"]           = relationship(back_populates="data_types")
    attributes: Mapped[list["Attribute"]] = relationship(back_populates="data_type", cascade="all, delete-orphan")


class Attribute(Base):
    __tablename__ = "attributes"

    id:           Mapped[int]      = mapped_column(Integer, primary_key=True, autoincrement=True)
    data_type_id: Mapped[int]      = mapped_column(ForeignKey("data_types.id"), nullable=False, index=True)
    field_name:   Mapped[str]      = mapped_column(Text, nullable=False)
    is_mandatory: Mapped[bool]     = mapped_column(Boolean, nullable=False, default=False)
    field_type:   Mapped[str|None] = mapped_column(Text, nullable=True)
    ref_spec:     Mapped[str|None] = mapped_column(Text, nullable=True)
    ref_type:     Mapped[str|None] = mapped_column(Text, nullable=True)
    description:  Mapped[str|None] = mapped_column(Text, nullable=True)

    data_type: Mapped["DataType"] = relationship(back_populates="attributes")


class Endpoint(Base):
    __tablename__ = "endpoints"

    id:           Mapped[int]      = mapped_column(Integer, primary_key=True, autoincrement=True)
    api_id:       Mapped[int]      = mapped_column(ForeignKey("apis.id"), nullable=False, index=True)
    path:         Mapped[str]      = mapped_column(Text, nullable=False)
    method:       Mapped[str]      = mapped_column(Text, nullable=False)
    operation_id: Mapped[str|None] = mapped_column(Text, nullable=True)
    summary:      Mapped[str|None] = mapped_column(Text, nullable=True)
    clause_ref:   Mapped[str|None] = mapped_column(Text, nullable=True)

    api: Mapped["Api"] = relationship(back_populates="endpoints")


class CrossRef(Base):
    __tablename__ = "cross_refs"
    __table_args__ = (
        UniqueConstraint(
            'source_spec_id', 'source_clause_id',
            'target_spec_id', 'target_clause_id',
            name='uq_cross_ref',
        ),
    )

    id:               Mapped[int]      = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_spec_id:   Mapped[str]      = mapped_column(Text, nullable=False, index=True)
    source_clause_id: Mapped[str|None] = mapped_column(Text, nullable=True)
    target_spec_id:   Mapped[str]      = mapped_column(Text, nullable=False)
    target_clause_id: Mapped[str|None] = mapped_column(Text, nullable=True)
    context_snippet:  Mapped[str|None] = mapped_column(Text, nullable=True)
    resolved:         Mapped[bool]     = mapped_column(Boolean, default=False)
