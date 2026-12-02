; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float>, <64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

define void @__pypto_vf_dspark_vector_3(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i32, ptr addrspace(6) %0, i64 24768
  %3 = getelementptr float, ptr addrspace(6) %0, i64 8320
  %4 = getelementptr float, ptr addrspace(6) %0, i64 8192
  %5 = getelementptr float, ptr addrspace(6) %0, i64 8288
  br label %6

6:                                                ; preds = %aivscope.latch, %1
  %7 = phi i64 [ %102, %aivscope.latch ], [ 0, %1 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %103

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %2, i32 0, i32 0, i32 0)
  %12 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %2, i32 256, i32 0, i32 0)
  %13 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %2, i32 512, i32 0, i32 0)
  %14 = getelementptr float, ptr addrspace(6) %3, i64 0
  %15 = getelementptr float, ptr addrspace(6) %3, i64 2048
  %16 = getelementptr float, ptr addrspace(6) %3, i64 4096
  %17 = getelementptr bfloat, ptr addrspace(6) %0, i64 0
  %18 = getelementptr bfloat, ptr addrspace(6) %0, i64 64
  %19 = getelementptr float, ptr addrspace(6) %4, i64 32
  %20 = getelementptr bfloat, ptr addrspace(6) %0, i64 128
  %21 = getelementptr float, ptr addrspace(6) %4, i64 64
  %22 = call <256 x i1> @llvm.hivm.pset.b32(i32 1)
  %23 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %10, i32 1)
  %24 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0xC6293E5940000000, <256 x i1> %10, i32 1)
  %25 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %11, <64 x i32> %23, <256 x i1> %10)
  %26 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %12, <64 x i32> %23, <256 x i1> %10)
  %27 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %13, <64 x i32> %23, <256 x i1> %10)
  br label %28

28:                                               ; preds = %41, %9
  %29 = phi i16 [ %100, %41 ], [ 0, %9 ]
  %30 = phi ptr addrspace(6) [ %50, %41 ], [ %14, %9 ]
  %31 = phi ptr addrspace(6) [ %44, %41 ], [ %15, %9 ]
  %32 = phi ptr addrspace(6) [ %47, %41 ], [ %16, %9 ]
  %33 = phi ptr addrspace(6) [ %77, %41 ], [ %17, %9 ]
  %34 = phi ptr addrspace(6) [ %80, %41 ], [ %18, %9 ]
  %35 = phi ptr addrspace(6) [ %81, %41 ], [ %19, %9 ]
  %36 = phi ptr addrspace(6) [ %85, %41 ], [ %20, %9 ]
  %37 = phi ptr addrspace(6) [ %86, %41 ], [ %21, %9 ]
  %38 = phi ptr addrspace(6) [ %90, %41 ], [ %5, %9 ]
  %39 = phi ptr addrspace(6) [ %99, %41 ], [ %4, %9 ]
  %40 = icmp slt i16 %29, 32
  br i1 %40, label %41, label %101

41:                                               ; preds = %28
  %42 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %31, i32 256, i32 0, i32 1)
  %43 = extractvalue { <64 x float>, ptr addrspace(6) } %42, 0
  %44 = extractvalue { <64 x float>, ptr addrspace(6) } %42, 1
  %45 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %32, i32 256, i32 0, i32 1)
  %46 = extractvalue { <64 x float>, ptr addrspace(6) } %45, 0
  %47 = extractvalue { <64 x float>, ptr addrspace(6) } %45, 1
  %48 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %30, i32 256, i32 0, i32 1)
  %49 = extractvalue { <64 x float>, ptr addrspace(6) } %48, 0
  %50 = extractvalue { <64 x float>, ptr addrspace(6) } %48, 1
  %51 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %43, float 0x3FA6A09E60000000, <256 x i1> %10)
  %52 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %46, float 0x3FA6A09E60000000, <256 x i1> %10)
  %53 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %49, float 0x3FA6A09E60000000, <256 x i1> %10)
  %54 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %51, <64 x float> %24, <256 x i1> %26)
  %55 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %52, <64 x float> %24, <256 x i1> %27)
  %56 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %53, <64 x float> %24, <256 x i1> %25)
  %57 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %55, <64 x float> %54, <256 x i1> %10)
  %58 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %54, <64 x float> %56, <256 x i1> %10)
  %59 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %56, <256 x i1> %10)
  %60 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %57, <64 x float> %56, <256 x i1> %10)
  %61 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %24, <64 x float> %59, <256 x i1> %22)
  %62 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %58, <256 x i1> %10)
  %63 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %60, <256 x i1> %10)
  %64 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %62, <64 x float> %24, <256 x i1> %22)
  %65 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %61, <256 x i1> %10, i32 1)
  %66 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %63, <64 x float> %24, <256 x i1> %22)
  %67 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %53, <64 x float> %65, <256 x i1> %25, i32 1)
  %68 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %61, <64 x float> %64, <256 x i1> %22, i32 1)
  %69 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %64, <256 x i1> %10, i32 1)
  %70 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %51, <64 x float> %69, <256 x i1> %26, i32 1)
  %71 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %66, <256 x i1> %10, i32 1)
  %72 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %64, <64 x float> %66, <256 x i1> %22, i32 1)
  %73 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %67, <256 x i1> %10)
  %74 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %67, <256 x i1> %10, i32 0, i32 0, i32 0)
  %75 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %52, <64 x float> %71, <256 x i1> %27, i32 1)
  %76 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %73, <64 x float> %68, <256 x i1> %22)
  %77 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %74, ptr addrspace(6) %33, i32 384, i32 7, i32 1, <256 x i1> %10)
  %78 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %70, <256 x i1> %10)
  %79 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %70, <256 x i1> %10, i32 0, i32 0, i32 0)
  %80 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %79, ptr addrspace(6) %34, i32 384, i32 7, i32 1, <256 x i1> %10)
  %81 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %68, ptr addrspace(6) %35, i32 4, i32 5, i32 1, <256 x i1> undef)
  %82 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %76, <64 x float> %78, <256 x i1> %22)
  %83 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %75, <256 x i1> %10, i32 0, i32 0, i32 0)
  %84 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %75, <256 x i1> %10)
  %85 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %83, ptr addrspace(6) %36, i32 384, i32 7, i32 1, <256 x i1> %10)
  %86 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %72, ptr addrspace(6) %37, i32 4, i32 5, i32 1, <256 x i1> undef)
  %87 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %82, <64 x float> %72, <256 x i1> %22)
  %88 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %38, i32 4, i32 3, i32 1)
  %89 = extractvalue { <64 x float>, ptr addrspace(6) } %88, 0
  %90 = extractvalue { <64 x float>, ptr addrspace(6) } %88, 1
  %91 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %87, <64 x float> %84, <256 x i1> %22)
  %92 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %66, <64 x float> %89, <256 x i1> %22)
  %93 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %66, <64 x float> %92, <256 x i1> %22, i32 1)
  %94 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %89, <64 x float> %92, <256 x i1> %22, i32 1)
  %95 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %91, <64 x float> %93, <256 x i1> %22)
  %96 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %95, <64 x float> %94, <256 x i1> %22)
  %97 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %96, float 1.000000e+00, <256 x i1> %22)
  %98 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %93, <64 x float> %97, <256 x i1> %22)
  %99 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %98, ptr addrspace(6) %39, i32 4, i32 5, i32 1, <256 x i1> undef)
  %100 = add i16 %29, 1
  br label %28

101:                                              ; preds = %28
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %101
  %102 = add i64 %7, 1
  br label %6, !llvm.loop !1

103:                                              ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
