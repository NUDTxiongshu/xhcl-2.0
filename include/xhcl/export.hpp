#ifndef XHCL_EXPORT_H
#define XHCL_EXPORT_H

#if !defined(BUILD_SHARED_LIBS) || !defined(_WIN64)
#define XHCL_EXPORT
#define XHCL_NO_EXPORT
#else
#ifndef XHCL_EXPORT
#ifdef XHCL_EXPORTS
/* We are building this library */
#define XHCL_EXPORT __declspec(dllexport)
#else
/* We are using this library */
#define XHCL_EXPORT __declspec(dllimport)
#endif
#endif
#endif

#endif /* XHCL_EXPORT_H */
