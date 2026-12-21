; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmin.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vln.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__gate_select_routes_block__2_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 288
  %3 = getelementptr float, ptr addrspace(6) %0, i64 544
  %4 = getelementptr float, ptr addrspace(6) %0, i64 128
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %51, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %52

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = getelementptr float, ptr addrspace(6) %2, i64 0
  %11 = getelementptr float, ptr addrspace(6) %3, i64 0
  %12 = getelementptr float, ptr addrspace(6) %0, i64 0
  %13 = getelementptr float, ptr addrspace(6) %4, i64 0
  %14 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %9, i32 1)
  %15 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %9, i32 1)
  br label %16

16:                                               ; preds = %23, %8
  %17 = phi i16 [ %49, %23 ], [ 0, %8 ]
  %18 = phi ptr addrspace(6) [ %26, %23 ], [ %10, %8 ]
  %19 = phi ptr addrspace(6) [ %29, %23 ], [ %11, %8 ]
  %20 = phi ptr addrspace(6) [ %47, %23 ], [ %12, %8 ]
  %21 = phi ptr addrspace(6) [ %48, %23 ], [ %13, %8 ]
  %22 = icmp slt i16 %17, 2
  br i1 %22, label %23, label %50

23:                                               ; preds = %16
  %24 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %18, i32 256, i32 0, i32 1)
  %25 = extractvalue { <64 x float>, ptr addrspace(6) } %24, 0
  %26 = extractvalue { <64 x float>, ptr addrspace(6) } %24, 1
  %27 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %19, i32 256, i32 0, i32 1)
  %28 = extractvalue { <64 x float>, ptr addrspace(6) } %27, 0
  %29 = extractvalue { <64 x float>, ptr addrspace(6) } %27, 1
  %30 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %25, <256 x i1> %9)
  %31 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %25, float -1.000000e+00, <256 x i1> %9)
  %32 = call <64 x float> @llvm.hivm.vmin.s.x.v64f32(<64 x float> %25, <64 x float> %14, <256 x i1> %9)
  %33 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %25, <64 x float> %14, <256 x i1> %9)
  %34 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %30, float -1.000000e+00, <256 x i1> %9)
  %35 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %31, float -1.000000e+01, <256 x i1> %9)
  %36 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %32, <256 x i1> %9)
  %37 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %34, <256 x i1> %9)
  %38 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %35, <64 x float> %14, <256 x i1> %9)
  %39 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %37, float 1.000000e+00, <256 x i1> %9)
  %40 = call <64 x float> @llvm.hivm.vmin.s.x.v64f32(<64 x float> %38, <64 x float> %15, <256 x i1> %9)
  %41 = call <64 x float> @llvm.hivm.vln.x.v64f32(<64 x float> %39, <256 x i1> %9)
  %42 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %40, <64 x float> %36, <256 x i1> %9)
  %43 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %33, <64 x float> %41, <256 x i1> %9)
  %44 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %43, <64 x float> %42, <256 x i1> %9)
  %45 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %44, <256 x i1> %9)
  %46 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %45, <64 x float> %28, <256 x i1> %9)
  %47 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %45, ptr addrspace(6) %20, i32 256, i32 2, i32 1, <256 x i1> %9)
  %48 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %46, ptr addrspace(6) %21, i32 256, i32 2, i32 1, <256 x i1> %9)
  %49 = add i16 %17, 1
  br label %16

50:                                               ; preds = %16
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %50
  %51 = add i64 %6, 1
  br label %5, !llvm.loop !1

52:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
