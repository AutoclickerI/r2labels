// Candidate generation for regular grids of a 3-D thin-plate spline.
// Geometry is XYZ. Each materialized index in memory is ZYX.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {

using I = long long;
using Index = std::array<I, 3>;
using Vec = std::array<double, 3>;
using Matrix = std::array<Vec, 3>;
static_assert(sizeof(I) == 8 && sizeof(Index) == 24);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

constexpr I unit = I{1} << 36;
constexpr I half = unit / 2;
constexpr double limit = 0x1p24;  // Leave headroom below signed 64-bit range.

double norm2(Vec v) {
    return v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
}
Vec difference(Vec x, const double* p) {
    return {x[0]-p[0], x[1]-p[1], x[2]-p[2]};
}

struct Tile {
    const double* data;
    std::size_t count;
    Vec origin, step;
    int nx, ny, nz;
    char* out;
    std::vector<std::uint32_t> retry;

    Vec spacing{}, edge{}, intercept{}, remainder{}, margin{};
    Matrix linear{};
    std::array<Matrix, 3> quadratic{};
    std::vector<const double*> close;

    Vec normalized(Vec x) const {
        for (int j=0; j<3; ++j) x[j]=(x[j]-data[1+j])/data[0];
        return x;
    }

    // Expand the radial terms once for this tile. Close knots retain their
    // exact distances, including the cusp where a tangent does not exist.
    bool prepare() {
        const double scale=data[0];
        if (!(scale >= 0x1p-80 && scale <= 0x1p80)) return false;
        const Vec extent{.5*(nx-1),.5*(ny-1),.5*(nz-1)};
        Vec middle{}, max_abs{};
        for (int j=0; j<3; ++j) {
            if (!(std::abs(origin[j]) <= 0x1p52 && std::abs(step[j]) <= 0x1p52))
                return false;
            spacing[j]=step[j]/scale;
            edge[j]=extent[j]*spacing[j];
            middle[j]=origin[j]+step[j]*extent[j];
            max_abs[j]=std::abs(origin[j])+std::abs(step[j])*2*extent[j];
        }
        const Vec centre=normalized(middle);
        const double radius=std::sqrt(norm2(edge));

        for (int h=0; h<3; ++h) {
            const auto* m=data+4+4*h;
            const auto* s=data+16;
            const auto* absolute=data+28+4*h;
            intercept[h]=m[3]+s[h];
            double bound=absolute[3];
            for (int j=0; j<3; ++j) {
                intercept[h]+=m[j]*middle[j]+s[3+3*j+h]*centre[j];
                linear[h][j]=m[j]*scale+s[3+3*j+h];
                bound+=absolute[j]*max_abs[j];
            }
            // The geometric enclosure below is in real arithmetic. Pad for
            // normalization, matrix products, and the two summation orders.
            // Absolute terms count cancellation, even across a second affine.
            margin[h]=128*std::numeric_limits<double>::epsilon()*(count+16)*(1+bound);
            if (!(margin[h]>=0 && margin[h]<.5)) return false;
        }

        Vec max_close{};
        for (std::size_t t=0; t<count; ++t) {
            const auto* knot=data+40+6*t;
            Vec v=difference(centre,knot);
            const double d=std::sqrt(norm2(v));
            if (!std::isfinite(d)) return false;
            if (d<=2*radius || d<=0x1p-40) {
                close.push_back(knot);
                for (int h=0; h<3; ++h)
                    max_close[h]+=std::abs(knot[3+h])*(d+radius);
                continue;
            }
            for (auto& e:v) e/=d;
            for (int h=0; h<3; ++h) {
                const double w=knot[3+h];
                intercept[h]-=w*d;
                // ||v+r|| minus its quadratic at v is bounded in magnitude
                // by |r|^3 / (2*d*(d-radius)). See docs/method.md.
                remainder[h]+=std::abs(w)*radius/(2*d*(d-radius));
                for (int j=0; j<3; ++j) {
                    linear[h][j]-=w*v[j];
                    for (int l=j; l<3; ++l) {
                        const double entry=(j==l ? 1.0 : 0.0)-v[j]*v[l];
                        quadratic[h][j][l]-=w*entry/(2*d);
                    }
                }
            }
        }
        for (auto b:max_close) if (!(b<limit)) return false;
        return true;
    }

    char* axis(int h, int offset) const {
        // Three contiguous streams, in ZYX order, one element per output.
        return out+sizeof(I)*(offset+(2-h)*nx*ny*nz);
    }

    void defer(int offset, int n) {
        for (int h=0; h<3; ++h)
            std::memset(axis(h,offset),0,n*sizeof(I));
        for (int i=0; i<n; ++i) retry.push_back(offset+i);
    }

    // On a row the far field is a quadratic. Store the first term and
    // first and second forward differences. Coefficient quantization at
    // column i contributes at most (1+i+i*(i-1)/2)/2 fixed-point units.
    bool differences(double y, double z, Index& pos, Index& delta,
                     Index& second, Index& risk) const {
        const double x=-edge[0], step_x=spacing[0], span=nx+4;
        const double row_radius2=x*x+y*y+z*z;
        const double roundoff=.5*(1+nx+.5*nx*nx+close.size());
        for (int h=0; h<3; ++h) {
            const auto& q=quadratic[h];
            const auto& g=linear[h];
            const double c=intercept[h]+y*(g[1]+y*q[1][1]+2*z*q[1][2])+z*(g[2]+z*q[2][2]);
            const double b=g[0]+2*(y*q[0][1]+z*q[0][2]);
            const double start=c+x*(b+x*q[0][0]);
            const double curve=step_x*step_x*q[0][0];
            const double first=step_x*(b+2*x*q[0][0])+curve;
            const double error=margin[h]+remainder[h]*row_radius2;
            const double size=std::abs(start)+span*std::abs(first)+span*span*std::abs(2*curve);
            if (!(size<limit && error>=0 && error<.5)) return false;
            pos[h]=std::llround(start*unit)+half;
            delta[h]=std::llround(first*unit);
            second[h]=std::llround(2*curve*unit);
            risk[h]=static_cast<I>(std::ceil(error*unit+roundoff))+1;
            if (risk[h]>=half) return false;
        }
        return true;
    }

    void row(int j, int k) {
        const int offset=(k*ny+j)*nx;
        Index pos, delta, second, risk;
        const double y=(j-.5*(ny-1))*spacing[1];
        const double z=(k-.5*(nz-1))*spacing[2];
        if (!differences(y,z,pos,delta,second,risk)) {
            defer(offset,nx);
            return;
        }
        if (close.empty()) {
            std::array<unsigned,64> flagged{};
            for (int h=0; h<3; ++h) {
                const I a=pos[h], b=delta[h], c=second[h], tol=risk[h];
                auto* buffer=axis(h,offset);
                // Four independent subsequences of a quadratic. Successive
                // first differences over steps of four differ by 16*c.
                I p0=a, p1=a+b, p2=a+2*b+c, p3=a+3*b+3*c;
                I advance=4*b+6*c;
                auto emit=[&](int i,I q) {
                    const I cell=q>>36;
                    std::memcpy(buffer+i*sizeof(I),&cell,sizeof(I));
                    flagged[i]|=((q+tol)&(unit-1))<=2*tol;
                };
                int i=0;
                for (; i+3<nx; i+=4) {
                    emit(i,p0);
                    emit(i+1,p1);
                    emit(i+2,p2);
                    emit(i+3,p3);
                    p0+=advance;
                    p1+=advance+4*c;
                    p2+=advance+8*c;
                    p3+=advance+12*c;
                    advance+=16*c;
                }
                if (i<nx) emit(i,p0);
                if (i+1<nx) emit(i+1,p1);
                if (i+2<nx) emit(i+2,p2);
            }
            for (int i=0; i<nx; ++i) if (flagged[i]) retry.push_back(offset+i);
            return;
        }

        for (int i=0; i<nx; ++i) {
            auto value=pos;
            {
                const Vec p=normalized({origin[0]+i*step[0],origin[1]+j*step[1],origin[2]+k*step[2]});
                Vec total{};
                for (const auto* knot:close) {
                    const double d=std::sqrt(norm2(difference(p,knot)));
                    for (int h=0; h<3; ++h) {
                        const double term=d*knot[3+h];
                        total[h]+=std::abs(term);
                        if (!(total[h]<limit)) {
                            defer(offset+i,nx-i);
                            return;
                        }
                        value[h]-=std::llround(term*unit);
                    }
                }
            }
            bool unsafe=false;
            for (int h=0; h<3; ++h) {
                const auto f=value[h]&(unit-1);
                unsafe |= std::min(f,unit-f)<=risk[h];
                const I cell=value[h]>>36;
                std::memcpy(axis(h,offset+i),&cell,sizeof(I));
                pos[h]+=delta[h];
                delta[h]+=second[h];
            }
            if (unsafe) retry.push_back(offset+i);
        }
    }

    void run() {
        if (!prepare()) {
            defer(0,nx*ny*nz);
            return;
        }
        for (int k=0; k<nz; ++k)
            for (int j=0; j<ny; ++j) row(j,k);
    }
};

struct ReleaseGIL {
    PyThreadState* state=PyEval_SaveThread();
    ~ReleaseGIL() { PyEval_RestoreThread(state); }
};

// Transfer ownership of two buffers, also on the allocation error paths.
PyObject* pair(PyObject* a, PyObject* b) {
    PyObject* result = a && b ? PyTuple_Pack(2,a,b) : nullptr;
    Py_XDECREF(a);
    Py_XDECREF(b);
    return result;
}

PyObject* addresses(PyObject*, PyObject* args) {
    PyObject* params;
    Vec origin, step;
    int nx,ny,nz;
    if (!PyArg_ParseTuple(args,"S(ddd)(ddd)(iii)",&params,
                          &origin[0],&origin[1],&origin[2],&step[0],&step[1],&step[2],
                          &nx,&ny,&nz)) return nullptr;
    const Py_ssize_t bytes=PyBytes_GET_SIZE(params);
    if (bytes < 40*8 || (bytes-40*8)%48 || std::min({nx,ny,nz})<1
        || std::max({nx,ny,nz})>64) {
        PyErr_SetString(PyExc_ValueError,"invalid grid tile or coefficient record");
        return nullptr;
    }
    auto* values=PyByteArray_FromStringAndSize(nullptr,Py_ssize_t(nx)*ny*nz*sizeof(Index));
    if (!values) return nullptr;
    try {
        std::vector<double> input(bytes/8);
        std::memcpy(input.data(),PyBytes_AS_STRING(params),bytes);
        Tile tile{input.data(), (input.size()-40)/6, origin, step, nx,ny,nz,
                  PyByteArray_AS_STRING(values),{}};
        {
            ReleaseGIL release;
            tile.run();
        }
        auto* unsafe=PyBytes_FromStringAndSize(
            reinterpret_cast<const char*>(tile.retry.data()),tile.retry.size()*sizeof(std::uint32_t));
        return pair(values,unsafe);
    } catch (const std::bad_alloc&) {
        Py_DECREF(values);
        return PyErr_NoMemory();
    }
}

struct Addresses {
    Py_buffer view{};
    Py_ssize_t count=0;
    bool load(PyObject* object) {
        if (PyObject_GetBuffer(object,&view,PyBUF_STRIDES)<0) return false;
        if (view.ndim!=2 || view.itemsize!=8 || view.shape[1]!=3
            || view.strides[0]<8 || view.strides[1]<8 || view.len<0
            || view.len%sizeof(Index)!=0) {
            PyErr_SetString(PyExc_ValueError,"expected complete index triples");
            return false;
        }
        count=view.len/sizeof(Index);
        return true;
    }
    Index operator[](Py_ssize_t i) const {
        Index p;
        // A singleton dimension can have a different pitch in the
        // exported buffer. Use both strides, including on clipped slices.
        const auto* column=static_cast<const char*>(view.buf)+i*view.strides[0];
        for (int h=0; h<3; ++h) std::memcpy(&p[h],column+h*view.strides[1],sizeof(I));
        return p;
    }
    ~Addresses() { if (view.obj) PyBuffer_Release(&view); }
};

PyObject* bounds(PyObject*, PyObject* args) {
    PyObject* a;
    Index extent;
    if (!PyArg_ParseTuple(args,"O(LLL)",&a,&extent[0],&extent[1],&extent[2]))
        return nullptr;
    Addresses input;
    if (!input.load(a)) return nullptr;
    Index low=extent, high{};
    for (Py_ssize_t i=0; i<input.count; ++i) {
        const auto p=input[i];
        if (p[0]<0 || p[0]>=extent[0] || p[1]<0 || p[1]>=extent[1] ||
            p[2]<0 || p[2]>=extent[2]) continue;
        for (int j=0; j<3; ++j) {
            low[j]=std::min(low[j],p[j]);
            high[j]=std::max(high[j],p[j]+1);
        }
    }
    return Py_BuildValue("((LLL)(LLL))",low[0],low[1],low[2],high[0],high[1],high[2]);
}

PyObject* gather(PyObject*, PyObject* args) {
    PyObject *a, *block;
    Index low, size;
    int width;
    if (!PyArg_ParseTuple(args,"O(LLL)(LLL)Si",&a,&low[0],&low[1],&low[2],
                          &size[0],&size[1],&size[2],&block,&width)) return nullptr;
    Addresses input;
    if (!input.load(a)) return nullptr;
    I bytes=width;
    bool ok=width==1 || width==2 || width==4 || width==8;
    for (int j=0; j<3 && ok; ++j) {
        ok=low[j]>=0 && size[j]>0 && size[j]<=PY_SSIZE_T_MAX/bytes
           && low[j]<=std::numeric_limits<I>::max()-size[j];
        if (ok) bytes*=size[j];
    }
    if (!ok || PyBytes_GET_SIZE(block)!=bytes) {
        PyErr_SetString(PyExc_ValueError,"invalid source slab");
        return nullptr;
    }
    auto* out=PyByteArray_FromStringAndSize(nullptr,width*input.count);
    if (!out) return nullptr;
    auto* flags=PyByteArray_FromStringAndSize(nullptr,input.count);
    if (!flags) { Py_DECREF(out); return nullptr; }
    auto* dest=PyByteArray_AS_STRING(out);
    auto* valid=PyByteArray_AS_STRING(flags);
    const auto* src=PyBytes_AS_STRING(block);
    for (Py_ssize_t i=0; i<input.count; ++i) {
        const auto p=input[i];
        if (p[0]>=low[0] && p[0]<low[0]+size[0] &&
            p[1]>=low[1] && p[1]<low[1]+size[1] &&
            p[2]>=low[2] && p[2]<low[2]+size[2]) {
            const I at=((p[0]-low[0])*size[1]+(p[1]-low[1]))*size[2]+(p[2]-low[2]);
            valid[i]=1;
            if (width==1) dest[i]=src[at];
            else std::memcpy(dest+i*width,src+at*width,width);
        } else {
            valid[i]=0;
            std::memset(dest+i*width,0,width);
        }
    }
    return pair(out,flags);
}

// The exact evaluator only needs one kernel, minus Euclidean distance
// between triples. The caller batches rows to cap working memory.
PyObject* radial(PyObject*, PyObject* args) {
    PyObject *x, *y, *out;
    if (!PyArg_ParseTuple(args,"OOO",&x,&y,&out)) return nullptr;
    struct Rows {
        Py_buffer data{};
        bool load(PyObject* v) {
            if (PyObject_GetBuffer(v,&data,PyBUF_SIMPLE)<0) return false;
            if (data.len<0 || data.len%sizeof(Vec)) {
                PyErr_SetString(PyExc_ValueError,"expected a matrix of triples");
                return false;
            }
            return true;
        }
        Vec get(Py_ssize_t i) const {
            Vec p;
            std::memcpy(p.data(),static_cast<const char*>(data.buf)+sizeof(Vec)*i,sizeof(Vec));
            return p;
        }
        ~Rows() { if (data.obj) PyBuffer_Release(&data); }
    } left,right;
    if (!left.load(x) || !right.load(y)) return nullptr;
    const Py_ssize_t n=left.data.len/sizeof(Vec), m=right.data.len/sizeof(Vec);
    if (m && n>PY_SSIZE_T_MAX/8/m) {
        PyErr_SetString(PyExc_OverflowError,"distance table exceeds address space");
        return nullptr;
    }
    Py_buffer dest{};
    if (PyObject_GetBuffer(out,&dest,PyBUF_WRITABLE)<0) return nullptr;
    if (dest.len!=n*m*8) {
        PyBuffer_Release(&dest);
        PyErr_SetString(PyExc_ValueError,"incorrect distance destination");
        return nullptr;
    }
    // Each control axis is contiguous. Reuse one scratch matrix for
    // every panel of queries. Keep the norm's original operation order.
    auto load=[](const char* p) {
        double value;
        std::memcpy(&value,p,sizeof(double));
        return value;
    };
    if (m && n) {
        ReleaseGIL release;
        const auto* cx=static_cast<const char*>(right.data.buf);
        const auto* cy=cx+8*m;
        const auto* cz=cy+8*m;
        auto* answer=static_cast<char*>(dest.buf);
        for (Py_ssize_t i=0; i<n; ++i) {
            const auto a=left.get(i);
            for (Py_ssize_t j=0; j<m; ++j) {
                const double dx=a[0]-load(cx+j*8);
                const double dy=a[1]-load(cy+j*8);
                const double dz=a[2]-load(cz+j*8);
                const double value=-std::sqrt(dx*dx+dy*dy+dz*dz);
                std::memcpy(answer+j*8,&value,8);
            }
            answer+=m*8;
        }
    }
    PyBuffer_Release(&dest);
    Py_RETURN_NONE;
}

PyMethodDef methods[] = {
    {"radial",radial,METH_VARARGS,"Negative distance between XYZ triples."},
    {"addresses",addresses,METH_VARARGS,"Bounded grid candidates and indices to refine."},
    {"bounds",bounds,METH_VARARGS,"Minimal half-open box of in-bounds addresses."},
    {"gather",gather,METH_VARARGS,"Gather integer label bytes and validity."},
    {nullptr,nullptr,0,nullptr}
};

PyModuleDef module={PyModuleDef_HEAD_INIT,"_grid",nullptr,-1,methods,
                    nullptr,nullptr,nullptr,nullptr};

}  // namespace

PyMODINIT_FUNC PyInit__grid() { return PyModule_Create(&module); }
